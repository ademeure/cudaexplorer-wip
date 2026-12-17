"""What a serve's work and data directories record about a kernel, read from its files with no
serve: an imported kernel's marker (``import.json``) and index row, its captured launch rows and
symbol, and the build a version recorded (its defines and include dirs).

The serve wrote these, and the plan reader reads the same files the serve did (its data
directory is the plan file's own directory), so both read them through this module. The serve's
modules re-export each name where it lived (serve/import_records.py, serve/import_launches.py,
serve/buildmemo.py), so their callers are unchanged."""
from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

MARKER = "import.json"
MARKER_SCHEMA = "lineinfo-split/import-record@1"


def read_marker(workdir: str, name: str) -> Optional[dict]:
    try:
        with open(os.path.join(workdir, name, MARKER)) as f:
            m = json.load(f)
        return m if isinstance(m, dict) and m.get("schema") == MARKER_SCHEMA \
            else None
    except (OSError, ValueError):
        return None


def _has_item_store(data_dir: str) -> bool:
    # the test items/views.py:ensure_file makes before it renders a view: without one of these,
    # D/index.json is a plain file (a plan read on a data dir that never had a store)
    return any(os.path.exists(os.path.join(data_dir, part))
               for part in ("format.json", "items", "heads"))


def index_row(data_dir: str, name: str) -> Optional[dict]:
    """``name``'s row in the ``D/index.json`` catalog, or None.

    With an item store this reads only that kernel's picker head, rather than rendering and
    parsing the whole catalog: the view lists each kernel with a heads directory and a picker
    head, and shows a head it cannot read as ``catalog_heads.damaged_row``, so this answers
    exactly as a scan of the view did. Without a store the file is read as it is."""
    if not _has_item_store(data_dir):
        try:
            with open(os.path.join(data_dir, "index.json")) as f:
                idx = json.load(f)
        except (OSError, ValueError):
            return None
        for e in (idx.get("kernels") or []) if isinstance(idx, dict) else []:
            if isinstance(e, dict) and e.get("file") == f"{name}.json":
                return e
        return None
    return picker_index_row(data_dir, name)


def name_held(data_dir: str, name: str) -> bool:
    """Whether a kernel in ``data_dir`` holds ``name``: by its artifact (versions.artifact_claimed) or by its catalog
    row, which an import or a build that stopped before its version leaves behind. A build's scratch name
    (names.BUILD_SCRATCH_NAMES) is refused only for a name no kernel holds; the build, the import and the
    batch pipeline all ask this, and only for such a name."""
    from ..versions import artifact_claimed
    return artifact_claimed(data_dir, name) or index_row(data_dir, name) is not None


def new_kernel_scratch_error(data_dir: str, name) -> Optional[str]:
    """names.scratch_name_error for a name no kernel in ``data_dir`` holds yet (:func:`name_held`), else None."""
    from ..names import scratch_name_error
    why = scratch_name_error(name)
    return None if why is None or name_held(data_dir, name) else why


def listed_kernel(data_dir: str, kernel: str) -> bool:
    """Whether native authority has a live claim for this kernel."""
    from .. import items
    if not isinstance(kernel, str) or not kernel or "/" in kernel or kernel in (".", ".."):
        return False
    try:
        return items.heads.alive(data_dir, kernel)
    except (OSError, ValueError, items.ItemError):
        return False


def picker_index_row(data_dir: str, name) -> Optional[dict]:
    """The row ``catalog_heads.picker_rows`` gives for ``name``, read from that kernel's heads
    alone: its picker row, :func:`catalog_heads.damaged_row` when the head cannot be read, or
    None when the catalog does not list it."""
    from .. import catalog_heads, items
    kernel = catalog_heads.kernel_of_file(f"{name}.json")
    if kernel is None or not listed_kernel(data_dir, kernel):
        return None
    try:
        return catalog_heads.picker_row(data_dir, kernel)
    except items.ItemError as e:
        if e.code == "bad_head":            # not a kernel key: the view never lists it
            return None
        return catalog_heads.damaged_row(kernel, str(e))
    except (OSError, ValueError):
        return None


def is_imported(cfg, name: str) -> Optional[dict]:
    """The import marker, else the durable import index row."""
    if not isinstance(name, str) or not name \
            or not isinstance(getattr(cfg, "workdir", None), str):
        return None
    m = read_marker(cfg.workdir, name)
    if m is not None:
        return m
    row = index_row(cfg.data_dir, name)
    from ..import_artifact import ORIGIN
    if isinstance(row, dict) and row.get("origin") == ORIGIN:
        return {"subject": row.get("subject"), "dsl": row.get("dsl")}
    return None


def kparams_of(cubin: bytes, symbol: str) -> Optional[List[dict]]:
    """KPARAM_INFO of ``symbol`` as [{offset, bytes}], or None."""
    from .._capture import bundle_module
    bundle_module()
    from kscope_capture import cubin as _kc
    try:
        k = _kc.kernels(cubin).get(symbol)
    except Exception:
        return None
    if k is None:
        return None
    return [{"offset": int(o), "bytes": int(n)} for _ord, o, n in k["params"]]


def launch_rows(workdir: str, name: str) -> List[dict]:
    """``import.json`` launch rows, oldest first."""
    m = read_marker(workdir, name) or {}
    return [r for r in m.get("launches") or [] if isinstance(r, dict)
            and isinstance(r.get("id"), str)]


def import_symbol(cfg, name: str, function: str) -> Optional[str]:
    """A recorded symbol or a unique DSL kernel name, or None."""
    m = read_marker(cfg.workdir, name)
    if m is None or not isinstance(function, str):
        return None
    ks = m.get("kernels")
    if not isinstance(ks, list):
        from ..versions import read_artifact
        try:          # an import recorded before the marker kept its kernels
            ks = ((read_artifact(cfg.data_dir, name).get("import") or {}).get("kernels")) or []
        except (OSError, ValueError, AttributeError):
            ks = []
    ks = [k for k in ks if isinstance(k, dict) and k.get("symbol")]
    if any(k["symbol"] == function for k in ks):
        return function
    named = [k["symbol"] for k in ks if k.get("name") == function]
    return named[0] if len(named) == 1 else None


def recorded_build(data_dir: str, name: str) -> dict:
    """The build block of kernel ``name``'s current version, or {} when it is unknown. The
    current artifact is that version's own payload (versions.artifact_path), so no build can land
    between the two."""
    from .. import items, versions
    try:
        with items.reading(data_dir):
            desc = versions.descriptor_of(
                data_dir, versions.alias_version_id(data_dir, name + ".json"), kernel=name)
    except (OSError, ValueError):
        return {}
    blk = (desc or {}).get("build")
    return blk if isinstance(blk, dict) else {}      # descriptor_of hands out a fresh copy


def tree_include_dirs(build: dict) -> List[str]:
    """A tree build's -I dirs, relative to its root and in its order, as its version recorded
    them; a build from before the record gets the root, which is all a project target takes."""
    dirs = build.get("include_dirs")
    if isinstance(dirs, list) and all(isinstance(d, str) and d for d in dirs):
        return list(dirs)
    return ["."]


def tree_search_dirs(build: dict) -> List[str]:
    """A tree build's include search, relative to its root, as its compiles ran it: its recorded
    dirs in their order, or the root when it named none (verify.search_dirs). A reader
    of the tree takes this; a rebuild re-posts :func:`tree_include_dirs`."""
    return tree_include_dirs(build) or ["."]


def recorded_defines(build: dict) -> List[str]:
    """The define tokens (``NAME`` or ``NAME=VALUE``) a build block recorded, as every reader of
    the record takes them: the strings of its ``defines`` list, and none when it is not a list."""
    defines = build.get("defines")
    return [t for t in defines if isinstance(t, str)] if isinstance(defines, list) else []


def source_build(workdir: str, data_dir: str, name: str, src_path: str,
                 build: Optional[dict] = None) -> Tuple[Optional[str], List[str], List[str]]:
    """``(tree root, -I dirs, define tokens)`` that read ``name``'s source at ``src_path``, where it
    lies, as its build compiled it: a tree's root and its recorded dirs in their order, or None and
    the source's own directory for one file; the defines its build recorded. ``build``: the
    settings of the build whose cubin the read serves (a pending one's, :func:`prep_build`);
    default the version of record's."""
    build = recorded_build(data_dir, name) if build is None else build
    defines = recorded_defines(build)
    tree = os.path.realpath(os.path.join(workdir, name, "tree"))
    if not os.path.realpath(src_path).startswith(tree + os.sep):
        return None, [os.path.dirname(os.path.abspath(src_path))], defines
    return tree, [os.path.normpath(os.path.join(tree, d)) for d in tree_search_dirs(build)], defines
