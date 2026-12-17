"""Hermetic ``POST /api/library_source`` and ``POST /api/library_symbol``: a library header a
build read, and which of them declare a name.

A build's artifact lists its library sources (``library_files_index``,
pipeline_rows._collect_library_files): each header its line table cites that its own dependency
scan read, with the library root it is under, its size and its sha256. The serve also keeps every
header the build that made the version on screen read, under a root other than ``host``
(library_sources.deps_of, from the memo's rows), so Go to Definition can open a header no frame
cites. ``library_source`` hands the
page one of either list by the header's label; ``library_symbol`` names the headers of the second
list that declare a name (library_names.py), and the page's own scan of their text finds the line.
A request never names a path, and a file is read only while it still has the recorded hash
(library_sources.read). Both run in the serve, never on the kernel's lane, so neither waits for nor
holds up a build of the kernel (op_table.py).
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

from .. import library_names, library_sources
from . import artifact_parse, tool_roots  # noqa: F401  (tool_roots: a release's own host compiler)
from .listing_src import current_file
from .validate import _OpConfig, _req_name, keys_hint, refuse, unknown_keys

LIBRARY_SOURCE_KEYS = frozenset({"name", "path"})
LIBRARY_SYMBOL_KEYS = frozenset({"name", "symbol", "class"})
#: the headers library_symbol names at most, best first
SYMBOL_HEADERS_MAX = 8
_IDENTIFIER = re.compile(r"[A-Za-z_]\w{0,127}")


def _build_deps(cfg: _OpConfig, name: str) -> Optional[list]:
    """``[[label, root, sha256]]`` of the library headers the build that made the kernel's version
    on screen read, or None when none are recorded (library_sources.deps_of)."""
    return library_sources.deps_of(cfg.workdir, name)


def _bad(error: str) -> Tuple[int, dict]:
    return refuse(400, "request", "bad_request", error, hint=keys_hint("library_source"))


def _op_library_source(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """One library header of the kernel's current build, by the label its frames give; nothing runs."""
    err = unknown_keys(body, LIBRARY_SOURCE_KEYS, "library_source")
    if err is not None:
        return err
    name, err = _req_name(body)
    if err is not None:
        return _bad(err[1]["error"])
    label = body.get("path")
    if not isinstance(label, str) or not label or len(label) > 512:
        return _bad("'path' is a library header as a frame names it, such as "
                    "cub/block/block_scan.cuh")
    if not library_sources.depth(cfg.data_dir):
        return refuse(403, "request", "library_depth_off",
                      "library headers are turned off in this workspace's settings", name=name)
    path = current_file(cfg.data_dir, name)
    if path is None:
        return refuse(404, "request", "unknown_artifact", f"no artifact {name!r} in the data dir",
                      hint="GET /api/status lists the catalog under `kernels`")
    try:
        art = artifact_parse.load(path)
    except (OSError, ValueError) as e:
        return refuse(500, "artifact", "unreadable_artifact",
                      f"artifact {name}.json is unreadable: {type(e).__name__}: {e}")
    index = art.get("library_files_index") if isinstance(art, dict) else None
    entry = next((e for e in index or () if isinstance(e, dict) and e.get("path") == label), None)
    if entry is None:
        # a header no frame cites, which the build read all the same (Go to Definition)
        row = next((r for r in _build_deps(cfg, name) or ()
                    if r[0] == label and r[1] != library_sources.HOST), None)
        entry = None if row is None else {"path": label, "root": row[1], "sha256": row[2], "readable": True}
    if entry is None:
        return refuse(404, "request", "not_a_library_source",
                      f"the current build of {name!r} read no library header {label!r}", name=name,
                      hint="the artifact's library_files_index lists the headers this build read")
    if not entry.get("readable") or not isinstance(entry.get("sha256"), str):
        return refuse(409, "artifact", "library_source_unreadable",
                      str(entry.get("skip_reason") or "this header's text was not recorded as readable"),
                      name=name)
    root = entry.get("root")
    if root in library_sources.hidden_from(cfg.data_dir, getattr(cfg, "private_workspace", False)):
        # the frame still shows; this line stands where the header's text would (the owner's ruling of
        # 2026-11-11 for the toolkit's headers)
        return refuse(403, "request", "library_text_owner_only",
                      library_sources.owner_only_reason(root), name=name)
    text, why = library_sources.read(root, label, entry["sha256"])
    if text is None:
        return refuse(409, "artifact", "library_source_changed", why, name=name)
    return 200, {"ok": True, "stage": "done", "name": name, "path": label, "root": root,
                 "bytes": entry.get("bytes"), "sha256": entry["sha256"], "source": text}


def _op_library_symbol(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The library headers of the kernel's recorded build that declare ``symbol``, best first; the
    page reads them with library_source and its own scan finds the line. ``class``, the class a
    qualifier names (``BR::TempStorage`` where ``BR`` aliases ``cub::BlockReduce<...>``), puts the
    headers that declare that class first. A header under a root this reader may not see is never
    named: ``hidden`` then says why a definition cannot be shown."""
    err = unknown_keys(body, LIBRARY_SYMBOL_KEYS, "library_symbol")
    if err is not None:
        return err
    name, err = _req_name(body)
    if err is not None:
        return refuse(400, "request", "bad_request", err[1]["error"], hint=keys_hint("library_symbol"))
    symbol = body.get("symbol")
    if not isinstance(symbol, str) or not _IDENTIFIER.fullmatch(symbol):
        return refuse(400, "request", "bad_request", "'symbol' is one C or C++ name, such as BlockReduce",
                      hint=keys_hint("library_symbol"))
    cls = body.get("class")
    if cls is not None and not (isinstance(cls, str) and _IDENTIFIER.fullmatch(cls)):
        return refuse(400, "request", "bad_request", "'class' is one C or C++ name, such as BlockReduce",
                      hint=keys_hint("library_symbol"))
    if not library_sources.depth(cfg.data_dir):
        return refuse(403, "request", "library_depth_off",
                      "library headers are turned off in this workspace's settings", name=name)
    if current_file(cfg.data_dir, name) is None:
        return refuse(404, "request", "unknown_artifact", f"no artifact {name!r} in the data dir",
                      hint="GET /api/status lists the catalog under `kernels`")
    rows = _build_deps(cfg, name)
    hidden_roots = library_sources.hidden_from(cfg.data_dir, getattr(cfg, "private_workspace", False))
    found, hidden = [], None
    for label, root, sha in rows or ():
        if root == library_sources.HOST:
            continue
        names = library_names.names_with(root, label, sha, symbol)
        kind = names.get(symbol) if names else None
        if kind is None:
            continue
        if root in hidden_roots:
            hidden = hidden or library_sources.owner_only_reason(root)
        else:
            found.append((names.get(cls) != library_names.TYPE, kind, label, root, sha))
    found.sort()
    return 200, {"ok": True, "stage": "done", "name": name, "symbol": symbol, "known": rows is not None,
                 "headers": [{"path": label, "root": root, "sha256": sha}
                             for _cls, _kind, label, root, sha in found[:SYMBOL_HEADERS_MAX]],
                 "hidden": hidden}
