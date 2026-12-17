"""The kernel catalog as heads: each kernel's picker
row is its ``picker`` head and its tags and archive mark its ``meta`` head. ``D/index.json`` and
``D/kernel_meta.json`` are views rendered from those heads in today's shapes, so their readers do
not change, and a kernel's removal (dropping its heads) takes its rows out of both.

A ``picker`` head is ``{"row": <the index.json row>, "ns": <when it was written>}``. The index view
lists rows by that time, then by name, so a rebuilt kernel's row moves to the end as it did when the
catalog file was merged in place. A ``meta`` head is the kernel's ``kernel_meta.json`` row itself.
"""
from __future__ import annotations

import json
import time
from typing import Dict, Optional

from . import items
from .names import RESERVED_NAME_CODE, reserved_name_error

INDEX_SCHEMA = "lineinfo-split/index@1"
META_SCHEMA = "lineinfo-split/kernel-meta@1"
PICKER = "picker"
META = "meta"


def kernel_of_file(file) -> Optional[str]:
    """The kernel a picker row's ``file`` names (``<name>.json``), or None."""
    if isinstance(file, str) and file.endswith(".json") and "/" not in file:
        return file[:-len(".json")] or None
    return None


def _picker_row(kernel: str, doc: dict) -> dict:
    # a head of valid JSON that is no object is as unreadable as one of the wrong shape
    row, ns = (doc.get("row"), doc.get("ns")) if isinstance(doc, dict) else (None, None)
    if not (isinstance(row, dict) and isinstance(ns, int) and not isinstance(ns, bool)
            and kernel_of_file(row.get("file")) == kernel):
        raise items.ItemError("head_unreadable",
                              f"the picker head of {kernel!r} is not {{row, ns}} naming {kernel}.json")
    # A build from several files keeps its main file's stem in "kernel" (a.cu -> "a"), which space_report reads to
    # find the tree's build folder, so the picker and the breadcrumb, which show label before kernel, listed the
    # Multi-File Project as "a". Label it by the name the person gave it, saved rows included.
    if (row.get("live") and not row.get("origin") and row.get("label") is None
            and row.get("kernel", kernel) != kernel):
        return dict(row, label=kernel)
    return row


def damaged_row(kernel: str, why: str) -> dict:
    """The row the picker shows for a kernel whose picker head cannot be read: its name, so a
    person can open or delete it, and why its own row is missing."""
    return {"kernel": kernel, "file": f"{kernel}.json", "damaged": why}


#: when verbatim builds began (serve/look_measure.py VERBATIM_BEGAN, 2026-11-08T16:40Z), as a picker
#: head's ``ns``: no row written before then is a verbatim build's
_VERBATIM_BEGAN_NS = 1794156000 * 10**9
#: (data dir, kernel, the row's ns) -> whether its build was verbatim, for a row from before rows
#: said it: a row never changes without a new ns, so each is looked up once in a process
_ROW_VERBATIM: dict = {}
_ROW_VERBATIM_MAX = 4096


def _with_mode(data_dir: str, kernel: str, ns: int, row: dict) -> dict:
    """``row`` with ``verbatim: true`` when it is a verbatim build's row written before rows said
    it (serve/recompile_persist.py _index_entry), from its build's record
    (versions.py recorded_verbatim), so an old verbatim build shows no proof tick in the
    picker (webui/app_nav.js) without a rebuild. Only a row that shows the tick, split nothing and
    was written since verbatim builds began can be one, so no other row is looked up. The record
    alone, because a catalog render reads no payload (items/views.py render): a build whose record
    does not say (one of the reported case's, or an older install's) keeps its row until it is built again."""
    if "verbatim" in row or not row.get("identical") or row.get("stmts_transformed") \
            or ns < _VERBATIM_BEGAN_NS:
        return row
    key = (data_dir, kernel, ns)
    if key not in _ROW_VERBATIM:
        from .versions import alias_version_id, recorded_verbatim
        try:
            said = recorded_verbatim(data_dir, alias_version_id(data_dir, kernel + ".json"), kernel)
        except Exception:                   # noqa: BLE001 — no build to read now
            said = None
        if said is None:                    # the row stands, and is asked again next time
            return row
        if len(_ROW_VERBATIM) >= _ROW_VERBATIM_MAX:
            _ROW_VERBATIM.clear()
        _ROW_VERBATIM[key] = said
    return dict(row, verbatim=True) if _ROW_VERBATIM[key] else row


def picker_rows(data_dir: str) -> list:
    """Every kernel's picker row, in the index view's order; a damaged head reads as
    :func:`damaged_row`, first. A verbatim build's row from before rows said it says so
    (:func:`_with_mode`)."""
    rows = []
    for k, doc in items.heads.read_all(data_dir, PICKER).items():
        try:
            if isinstance(doc, items.ItemError):
                raise doc
            row = _picker_row(k, doc)       # first: it refuses a head without its ns
            rows.append(((doc["ns"], k), _with_mode(data_dir, k, doc["ns"], row)))
        except items.ItemError as e:
            rows.append(((0, k), damaged_row(k, str(e))))
    return [r for _key, r in sorted(rows, key=lambda kr: kr[0])]


def render_index(data_dir: str) -> bytes:
    """``D/index.json``: today's catalog, encoded as the catalog writer encoded it."""
    return json.dumps({"schema": INDEX_SCHEMA, "kernels": picker_rows(data_dir)},
                      indent=2).encode("utf-8")


def picker_head(row) -> tuple:
    """``((kernel, PICKER), {"row": row})``, the head that makes ``row`` its kernel's picker row
    but for its ``ns``, which its writer adds as it writes it; or a refusal of a row that names no
    ``<name>.json``, or a reserved name."""
    kernel = kernel_of_file(row.get("file") if isinstance(row, dict) else None)
    if kernel is None:
        raise items.ItemError("bad_head", f"a picker row names its file <name>.json, not {row!r}")
    why = reserved_name_error(kernel)
    if why is not None:                     # the backstop: every new kernel's row reaches this
        raise items.ItemError(RESERVED_NAME_CODE, why)
    return (kernel, PICKER), {"row": json.loads(json.dumps(row))}


def put_picker_row(data_dir: str, row: dict) -> None:
    """Make ``row`` its kernel's picker row (replacing any), making the kernel when it is new
    (``items.heads.claim``: ``kernel_gone`` when it was deleted since the running op began). A
    new version writes it itself (versions.snapshot_version's ``picker_row``)."""
    (kernel, _name), new = picker_head(row)
    with items.heads.preparing(data_dir, [kernel]):
        # A creator claims under its continuous family and writer leases.
        items.heads.claim(data_dir, kernel)
        with items.heads.update(data_dir, kernel, PICKER) as document:
            document.clear()
            document.update(new, ns=time.time_ns())


def drop_picker_row(data_dir: str, kernel: str) -> None:
    """Take ``kernel``'s row out of the picker (its other heads, items and files stay)."""
    if items.heads.read(data_dir, kernel, PICKER):
        with items.heads.update(data_dir, kernel, PICKER) as doc:
            doc.clear()


def picker_row(data_dir: str, kernel: str) -> Optional[dict]:
    """``kernel``'s picker row, or None when it has none."""
    doc = items.heads.read(data_dir, kernel, PICKER)
    # only no head at all ({}) is none: a falsy head of another type ([], 0, "") is damaged, as picker_rows shows it
    return None if doc == {} else _picker_row(kernel, doc)


def picker_candidates(data_dir: str, token: str) -> list:
    """Rows naming an exact file, else a bare filename or label, retaining matched families.

    File lookups seek one head, and label lookups seek only that label's indexed heads.
    Rechecking under each family's admission keeps a changed label out of the result.
    """
    bare = token.removesuffix(".json")

    def selected(kernels, *, exact=False):
        rows = []
        for kernel in kernels:
            with items.family.ensure(data_dir, kernel, what="resolve a picker row"):
                try:
                    doc = items.heads.read(data_dir, kernel, PICKER)
                    if not doc:
                        continue
                    row = _picker_row(kernel, doc)
                    order = doc["ns"]
                except items.ItemError as e:
                    row, order = damaged_row(kernel, str(e)), 0
                if (row.get("file") == token if exact else
                        row.get("kernel") == token
                        or str(row.get("file", "")).removesuffix(".json") == bare):
                    rows.append(((order, kernel), row))
        return [row for _key, row in sorted(rows)]

    if token.endswith(".json"):
        with items.reading(data_dir) as db:
            exact = [r[0] for r in db.execute(
                "SELECT kernel FROM heads WHERE kernel=? AND name='picker'", (bare,))]
        rows = selected(exact, exact=True)
        if rows:
            return rows
    with items.reading(data_dir) as db:
        kernels = [r[0] for r in db.execute(
            "SELECT kernel FROM heads WHERE kernel=? AND name='picker' UNION "
            "SELECT kernel FROM heads INDEXED BY heads_picker_label "
            "WHERE name='picker' AND json_extract(document,'$.row.kernel')=?",
            (bare, token))]
    return selected(kernels)


def meta_rows(data_dir: str) -> Dict[str, dict]:
    """``{kernel: its kernel_meta row}`` for every kernel with a readable one. A damaged one is
    left out (the tags read as none, as load_meta reads a damaged file); writing it refuses
    (serve/catalog_ops.py:locked_meta_row)."""
    return {k: doc for k, doc in items.heads.read_all(data_dir, META).items()
            if not isinstance(doc, items.ItemError)}


def render_kernel_meta(data_dir: str) -> bytes:
    """``D/kernel_meta.json``: today's document, encoded as its writer encoded it."""
    doc = {"schema": META_SCHEMA, "kernels": meta_rows(data_dir)}
    return json.dumps(doc, indent=1, sort_keys=True).encode("utf-8")
