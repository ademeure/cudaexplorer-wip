"""/api/project_*: save, list, load and delete authoring projects.

A project is the JSON bundle that rebuilds a session (sources, entry, reference,
input and output specs, dims, seed, geometry, tolerances, provenance). Nothing
executes, so the ops stay available under ``--no-allow-run``. Documents live at
``<data_dir>/projects/<id>.json``, written atomically; re-saving an id overwrites,
and an omitted id derives from the project name.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
from rsi_core import forksafe
import re
import shutil
import time
from typing import Optional, Tuple

from rsi_core.io import LockRefused, atomic_write_json, locked

from .run import req400
from ..statkey import stat_key, still
from ..share_store import open_served_file
from ..launch.roots import project_h5_owner
from .validate import _OpConfig

_PROJECT_SCHEMA = "lineinfo-split/project@1"
# `<id>.index.json` is project2.py's derived sidecar, so an id ending in '.index'
# would clobber another project's state: save re-slugs it, load/delete/build
# refuse it. IGNORECASE for case-insensitive filesystems.
_ID_RE = re.compile(r"^(?!.*\.index$)[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$",
                    re.IGNORECASE)
_MAX_PROJECT_BYTES = 4 * 1024 * 1024
_MAX_LIST = 500

# Fields stored verbatim (types validated: this is state, not code). An unknown
# key refuses by name; custom data goes under `extra`.
_STR = ("name", "source", "function", "arch", "gpu_type", "notes",
        "baseline", "selected", "category")
_OBJ = ("reference", "dims", "defines", "links", "extra")
# `attempts` holds candidate variants sharing this harness (validated at run
# time); top-level `source`/`function` stay the selected one for v1 readers.
_LIST = ("inputs", "outputs", "params", "grid", "block", "attempts")
_NUM = ("seed", "smem", "atol", "rtol")
# an integer as the MCP reply rule spells one past 2**53
_DECIMAL_INT = re.compile(r"-?[0-9]{1,30}")


def _slug(s: str) -> str:
    # readable ASCII, plus a hash of the original so distinct names never collide
    base = re.sub(r"[^A-Za-z0-9_.\-]+", "-", str(s)).strip("-.")
    h = hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:8]
    if not base:
        return f"project-{h}"
    return f"{base[:55]}-{h}"


def _projects_dir(cfg: _OpConfig) -> str:
    d = os.path.join(cfg.data_dir, "projects")
    os.makedirs(d, exist_ok=True)
    return d


def _confined(pdir: str, pid: str) -> Optional[str]:
    """The project file path, or None unless its real path sits directly in the
    projects dir (a symlink must not disclose or overwrite another file)."""
    path = os.path.join(pdir, f"{pid}.json")
    rroot = os.path.realpath(pdir)
    rp = os.path.realpath(path)
    if os.path.dirname(rp) != rroot:
        return None
    return path


# a project@1 document's fields plus what the save stamps, so a loaded document saves back
_P1_KEYS = frozenset(_STR + _OBJ + _LIST + _NUM + (
    "schema", "id", "created_ns", "updated_ns", "archived"))

# the multi-file shape, named in @1 refusals: a doc without `schema` reads as
# @1, and its `files` would otherwise go unmentioned
P2_SHAPE = ('a multi-file project is {schema: "lineinfo-split/project@2", '
            'name, files: {"a.cu": {content}} (or {"a.cu": "text"}), '
            'targets: [{id, main, include_dirs?}]}')


def _req400_p1(msg: str, no_schema: bool) -> Tuple[int, dict]:
    """A project@1 refusal; one without `schema` also names the @2 shape."""
    if no_schema:
        msg += f" — {P2_SHAPE}"
    return req400(msg)


def _validate_project(body: dict) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    proj = body.get("project")
    if not isinstance(proj, dict):
        return None, req400("'project' must be an object — "
                             f"{P2_SHAPE}")
    no_schema = proj.get("schema") is None
    unknown = sorted(set(proj) - _P1_KEYS)
    if unknown:
        return None, _req400_p1(
            f"project@1 does not store {unknown}; nothing was saved (put "
            "custom data under 'extra')", no_schema)
    name = proj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, _req400_p1("project.name must be a non-empty string",
                                no_schema)
    src = proj.get("source")
    if not isinstance(src, str) or not src.strip():
        return None, _req400_p1(
            "project.source must be a non-empty CUDA string (project@1: one "
            "kernel source)", no_schema)
    out: dict = {"schema": _PROJECT_SCHEMA}
    for k in _STR:
        if proj.get(k) is not None:
            if not isinstance(proj[k], str):
                return None, req400(f"project.{k} must be a string")
            out[k] = proj[k]
    for k in _OBJ:
        if proj.get(k) is not None:
            if not isinstance(proj[k], dict):
                return None, req400(f"project.{k} must be an object")
            out[k] = proj[k]
    for k in _LIST:
        if proj.get(k) is not None:
            if not isinstance(proj[k], list):
                return None, req400(f"project.{k} must be a list")
            out[k] = proj[k]
    for k in _NUM:
        if proj.get(k) is not None:
            v = proj[k]
            if isinstance(v, str) and _DECIMAL_INT.fullmatch(v):
                # an MCP reply spells integers past 2**53 as decimal strings
                # (rsi_core.exact_ints): a document saved back keeps the value
                v = int(v)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None, req400(f"project.{k} must be a number")
            out[k] = v
    # catalog fields (docs/CATALOG.md): `category` takes the catalog's rule
    if "category" in out:
        from .catalog_ops import category_error
        why = category_error(out["category"])
        if why:
            return None, req400(f"project.category: {why}")
        if out["category"].strip():
            out["category"] = out["category"].strip()
        else:
            out.pop("category")
    if proj.get("archived") is not None:
        if not isinstance(proj["archived"], bool):
            return None, req400("project.archived must be true or false")
        if proj["archived"]:
            out["archived"] = True
    if len(json.dumps(out)) > _MAX_PROJECT_BYTES:
        return None, req400(f"project exceeds {_MAX_PROJECT_BYTES} bytes")
    return out, None


def _atomic_write(path: str, obj: dict) -> None:
    from . import project_owners
    with project_owners.writing(path, obj):
        # owner-only, as it always was; no fsync, because a live edit saves its project
        atomic_write_json(path, obj, indent=1, create_mode=0o600, fsync=False)


def _stamp(ns_hint) -> int:
    try:
        return int(ns_hint)
    except (TypeError, ValueError):
        return time.time_ns()


PROJECT_SAVE_KEYS = frozenset({"project", "id", "expect_updated_ns"})
PROJECTS_KEYS = frozenset({"loading_ok"})
PROJECT_LOAD_KEYS = frozenset({"id"})
PROJECT_DELETE_KEYS = frozenset({"id", "dry_run", "expect_updated_ns",
                                 "expect_doc_sha256"})


def _op_project_save(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Save a project document (project@2: targets, kernels, build seeds) under its name."""
    raw = body.get("project")
    schema = raw.get("schema") if isinstance(raw, dict) else None
    if schema not in (None, _PROJECT_SCHEMA, "lineinfo-split/project@2"):
        return req400(f"project.schema {schema!r} is not "
                       f"{_PROJECT_SCHEMA!r} or 'lineinfo-split/project@2'"
                       f" — {P2_SHAPE}")
    if schema == "lineinfo-split/project@2":
        from .project2_store import validate_project2
        proj, err = validate_project2(
            raw, nvcc_flags_policy=cfg.nvcc_flags_policy)
    else:
        proj, err = _validate_project(body)
    if err is not None:
        return err
    pid = body.get("id") or body.get("project", {}).get("id")
    if pid is None:
        pid = _slug(proj["name"])
    pid = str(pid)
    if not _ID_RE.match(pid):
        pid = _slug(pid)
    # `scratch` is reserved (the group no project claims,
    # docs/subject_graph/PLAN.md): case-insensitive, as the filesystem may be
    if pid.lower() == "scratch":
        return req400("project id 'scratch' is reserved for the synthetic "
                       "scratch group (kernels no project claims) — pick "
                       "another id")
    d = _projects_dir(cfg)
    path = _confined(d, pid)
    if path is None:
        return req400("project id resolves outside the projects directory")
    expect = body.get("expect_updated_ns")
    if expect is not None:
        try:
            expect = int(expect)
        except (TypeError, ValueError):
            return req400("'expect_updated_ns' must be an "
                           "integer nanosecond stamp")
    now = time.time_ns()
    created = now
    # One writer per project file (same flock as project2's pindex sidecar):
    # without it two guarded savers both pass the check, and a second server
    # on this data dir is supported.
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(locked(path, mkdir=False))
        except LockRefused as e:
            return 200, {"ok": False, "stage": "persist",
                         "error": f"could not lock project: {e}"}
        if os.path.exists(path):
            # zero means new: refuse by existence, including legacy documents
            # without a usable stamp
            if expect == 0:
                return 200, {
                    "ok": False, "stage": "conflict",
                    "error": f"project {pid} already exists — open it or "
                             "choose a different id",
                    "expected_updated_ns": 0}
            try:
                prev = json.load(open(path))
                if isinstance(prev, dict):
                    created = int(prev.get("created_ns", now))
                    # optimistic concurrency on the loaded updated_ns; absent overwrites
                    if expect is not None:
                        stored_ns = int(prev.get("updated_ns", 0))
                        # the stamp rode a JS float64 (ulp 256 ns near 2026),
                        # and real saves are ms apart: a 10 us window
                        if abs(stored_ns - expect) > 10_000:
                            return 200, {
                                "ok": False, "stage": "conflict",
                                "error": "the stored project changed since "
                                         "this editor loaded it (another "
                                         "tab, or a source-pane build wrote "
                                         "edits back) — reload to see the "
                                         "current document, or save without "
                                         "the guard to overwrite",
                                "stored_updated_ns": stored_ns,
                                "expected_updated_ns": expect}
            except (OSError, ValueError, TypeError):
                created = now
        proj["id"] = pid
        proj["created_ns"] = created
        proj["updated_ns"] = now
        # project@2 'nvcc_flags' seeds the targets' build records under the
        # document's lock; a target that cannot take it keeps the key in the
        # doc, and the reply names it.
        seeded: list = []
        seed_failed: dict = {}
        seed_kept: list = []
        if proj.get("schema") == "lineinfo-split/project@2" \
                and "nvcc_flags" in proj:
            from .project2_store import artifact_name, seed_build_records
            seeded, seed_failed = seed_build_records(
                cfg, pid, proj, proj.get("nvcc_flags"))
            # a target with its own record keeps it: say so, or the seed reads as applied
            seed_kept = [n for n in (artifact_name(pid, t["id"])
                                     for t in proj.get("targets") or [])
                         if n not in seeded and n not in seed_failed]
            if not seed_failed:
                proj.pop("nvcc_flags", None)
        try:
            _atomic_write(path, proj)
        except OSError as e:
            return 200, {"ok": False, "stage": "persist",
                         "error": f"could not save project: {e}"}
        # A dropped target loses its build record, or artifact_delete would
        # refuse its artifact as project-owned; the artifact becomes scratch.
        dropped_targets: list = []
        if proj.get("schema") == "lineinfo-split/project@2":
            from .project2_store import prune_pindex
            try:
                dropped_targets = prune_pindex(
                    cfg, pid, [t.get("id") for t in (proj.get("targets") or [])
                               if isinstance(t, dict)])
            except OSError:
                dropped_targets = []
    from .project2_store import doc_file_sha256
    shas = doc_file_sha256(proj)
    return 200, {"ok": True, "stage": "done", "id": pid,
                 "name": proj["name"], "schema": proj["schema"],
                 "updated_ns": now,
                 "rel": os.path.relpath(path, cfg.data_dir),
                 **({"file_sha256": shas} if shas else {}),
                 **({"build_seeded": seeded} if seeded else {}),
                 **({"dropped_targets": dropped_targets}
                    if dropped_targets else {}),
                 **({"build_seed_failed": seed_failed} if seed_failed
                    else {}),
                 **({"build_seed_kept": seed_kept,
                     "build_seed_note": "these targets' build settings "
                     "were already set and were kept; project_build "
                     "{nvcc_flags} sets every target's"} if seed_kept
                    else {})}


# Listing rows, memoized by (mtime_ns, size, inode): /api/projects parsed every
# document per call (51 MB per click on the live server). Rows are copied out.
_LISTING_LOCK = forksafe.fresh(threading.Lock())
_LISTING_ROWS: dict = {}          # path -> (sig, row or None)
_LISTING_MAX = 4096


def _listing_row(fp: str, fn: str):
    """One document's listing row, or None when unreadable or not an object."""
    sig = stat_key(fp)
    if sig is None:
        return None
    with _LISTING_LOCK:
        hit = _LISTING_ROWS.get(fp)
    if hit is not None and hit[0] == sig:
        return dict(hit[1]) if hit[1] is not None else None
    try:
        p = json.load(open(fp))
    except (OSError, ValueError):
        return None                      # not memoized: the next call retries
    row = None
    if isinstance(p, dict):
        row = {"id": p.get("id", fn[:-5]), "name": p.get("name"),
               "schema": p.get("schema"),
               "function": p.get("function"),
               "arch": p.get("arch"), "gpu_type": p.get("gpu_type"),
               "reference_kind": (p.get("reference") or {}).get("kind"),
               "updated_ns": p.get("updated_ns"),
               "links": p.get("links") or {}}
        if isinstance(p.get("category"), str) and p["category"].strip():
            row["category"] = p["category"].strip()
        if p.get("archived") is True:
            row["archived"] = True
    if still(fp, sig):
        with _LISTING_LOCK:
            _LISTING_ROWS[fp] = (sig, row)
            while len(_LISTING_ROWS) > _LISTING_MAX:
                _LISTING_ROWS.pop(next(iter(_LISTING_ROWS)))
    return dict(row) if row is not None else None


def _op_projects(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """List the saved project documents, newest first: each one's id, name, function, arch,
    gpu_type, reference kind and links. The rows carry no targets or build status, which the
    page reads from /api/subjects and an agent from list_kernels."""
    d = _projects_dir(cfg)
    rows = []
    rroot = os.path.realpath(d)
    for fn in os.listdir(d):
        if not fn.endswith(".json") or fn.endswith(".index.json"):
            continue
        fp = os.path.join(d, fn)
        if os.path.dirname(os.path.realpath(fp)) != rroot:
            continue                     # a symlink escaping the dir
        row = _listing_row(fp, fn)
        if row is None:
            continue
        rows.append(row)
    rows.sort(key=lambda r: r.get("updated_ns") or 0, reverse=True)
    return 200, {"ok": True, "schema": "lineinfo-split/projects@1",
                 "projects": rows[:_MAX_LIST], "count": len(rows)}


def _op_project_load(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Load one project document by name."""
    pid = body.get("id")
    if not isinstance(pid, str) or not _ID_RE.match(pid):
        return req400("'id' must be a valid project id")
    path = _confined(_projects_dir(cfg), pid)
    if path is None or not os.path.isfile(path):
        return 404, {"ok": False, "stage": "request",
                     "error": f"no project {pid!r}"}
    try:
        proj = json.load(open_served_file(path, "r"))
    except (OSError, ValueError) as e:
        return 200, {"ok": False, "stage": "load",
                     "error": f"project {pid!r} is unreadable: {e}"}
    if not isinstance(proj, dict):
        return 200, {"ok": False, "stage": "load",
                     "error": f"project {pid!r} is not a JSON object"}
    from .project2_store import doc_file_sha256, migrate_build_seed
    proj = migrate_build_seed(cfg, pid, proj, path)
    # per-file sha256: what project_build's base_sha256 names
    shas = doc_file_sha256(proj)
    return 200, {"ok": True, "stage": "done", "project": proj,
                 **({"file_sha256": shas} if shas else {})}


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _doc_bytes(path: str):
    """``(bytes, sha256)`` of a document, or ``(None, None)``. The sha is the
    delete guard's stamp: it works for legacy documents without
    ``updated_ns``, and any change moves it."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return None, None
    return raw, hashlib.sha256(raw).hexdigest()


def _delete_plan(cfg: _OpConfig, pid: str, path: str) -> dict:
    """Read-only: the document, its input bucket and its index go; built artifacts (now
    scratch) and the plan directory stay."""
    from .project2_store import _load_pindex, artifact_name
    from .validate import _sanitize_name
    # one read: the plan and its stamp describe the same bytes
    raw, sha = _doc_bytes(path)
    try:
        doc = json.loads(raw) if raw is not None else None
    except ValueError:
        doc = None
    doc = doc if isinstance(doc, dict) else {}
    built = _load_pindex(cfg, pid).get("targets") or {}
    targets = []
    seen = set()
    tids = [t.get("id") for t in (doc.get("targets") or [])
            if isinstance(t, dict) and isinstance(t.get("id"), str)]
    for tid in tids + sorted(set(built) - set(tids)):
        if tid in seen:
            continue
        seen.add(tid)
        rec = built.get(tid) if isinstance(built.get(tid), dict) else {}
        name = rec.get("artifact_name") or artifact_name(pid, tid)
        # a name the serve would read differently (`../victim` -> `victim`) is
        # never offered, or "its built kernels" could hit another kernel
        if not isinstance(name, str) or _sanitize_name(name) != name:
            targets.append({"id": tid, "artifact_name": str(name),
                            "built": False, "bad_name": True})
            continue
        from ..versions import has_artifact
        built_now = has_artifact(cfg.data_dir, name)
        row = {"id": tid, "artifact_name": name, "built": built_now}
        if built_now:
            # artifact_delete's `expect_fingerprint`, so a kernel rebuilt meanwhile stays
            from .artifact_ops import artifact_fingerprint
            row["fingerprint"] = artifact_fingerprint(cfg.data_dir, name)
        targets.append(row)
    sidecar = _confined(_projects_dir(cfg), f"{pid}.index")
    plans = os.path.join(_projects_dir(cfg), f"{pid}.plans")
    stamp = doc.get("updated_ns")
    return {
        "id": pid, "name": doc.get("name"),
        # echo as `expect_doc_sha256` to refuse changed bytes; `updated_ns` is
        # absent on legacy documents, so it cannot be the only guard
        "doc_sha256": sha,
        "updated_ns": stamp if isinstance(stamp, int)
        and not isinstance(stamp, bool) else None,
        "document": f"projects/{pid}.json",
        "index": (f"projects/{pid}.index.json"
                  if sidecar and os.path.isfile(sidecar) else None),
        "targets": targets,
        "kept": {"artifacts": [t["artifact_name"] for t in targets
                               if t["built"]],
                 "plans": (f"projects/{pid}.plans/"
                           if os.path.isdir(plans) else None)},
    }


def _op_project_delete(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Delete a project document, its input bucket and derived index; its built kernels stay as scratch; `dry_run` lists what would go with the document's `doc_sha256`, and `expect_doc_sha256` refuses a document that changed since."""
    pid = body.get("id")
    if not isinstance(pid, str) or not _ID_RE.match(pid):
        return req400("'id' must be a valid project id")
    # a bool: `dry_run: 1` must not run the real delete
    if body.get("dry_run") is not None and \
            not isinstance(body.get("dry_run"), bool):
        return req400("'dry_run' must be true or false")
    expect = body.get("expect_updated_ns")
    if isinstance(expect, str) and _DECIMAL_INT.fullmatch(expect):
        # an MCP reply spells a stamp past 2**53 as a decimal string
        expect = int(expect)
    if expect is not None and (isinstance(expect, bool)
                               or not isinstance(expect, int)):
        return req400("'expect_updated_ns' must be the integer "
                       "nanosecond stamp a dry run returned")
    expect_sha = body.get("expect_doc_sha256")
    if expect_sha is not None and (not isinstance(expect_sha, str)
                                   or not _SHA256_RE.match(expect_sha)):
        return req400("'expect_doc_sha256' must be the doc_sha256 a dry "
                       "run returned (64 lowercase hex digits)")
    path = _confined(_projects_dir(cfg), pid)
    if path is None or not os.path.isfile(path):
        if path is not None and body.get('dry_run') is not True:
            from . import project_owners
            with project_owners.deleting(cfg.data_dir, pid):
                pass
        return 404, {"ok": False, "stage": "request",
                     "error": f"no project {pid!r}"}
    if body.get("dry_run") is True:
        return 200, {"ok": True, "stage": "plan", "dry_run": True,
                     "would_delete": _delete_plan(cfg, pid, path)}
    # project_save's lock: no save lands between guard and unlink, and the
    # guard ties the delete to the version the caller reviewed
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(locked(path, mkdir=False))
        except LockRefused as e:
            return 200, {"ok": False, "stage": "persist",
                         "error": f"could not lock project: {e}"}
        if not os.path.isfile(path):
            return 404, {"ok": False, "stage": "request",
                         "error": f"no project {pid!r}"}
        # No guard is still a delete (older API/MCP callers); the web UI always sends one.
        if expect is not None or expect_sha is not None:
            raw, sha = _doc_bytes(path)
            try:
                stored = int(json.loads(raw).get("updated_ns"))
            except (ValueError, TypeError, AttributeError):
                stored = None
            moved = (expect_sha is not None and sha != expect_sha) or (
                # same float64 tolerance as project_save
                expect is not None and (stored is None
                                        or abs(stored - expect) > 10_000))
            if moved:
                return 409, {"ok": False, "stage": "conflict",
                             "code": "project_changed",
                             "error": f"project {pid!r} changed since that "
                                      "plan was made — review it again; "
                                      "nothing was deleted",
                             "stored_doc_sha256": sha,
                             "expected_doc_sha256": expect_sha,
                             "stored_updated_ns": stored,
                             "expected_updated_ns": expect}
        from . import project_owners
        with project_owners.deleting(cfg.data_dir, pid):
            try:
                bucket = project_h5_owner(cfg.data_dir, pid)
                if os.path.islink(bucket):
                    os.unlink(bucket)
                elif os.path.exists(bucket):
                    shutil.rmtree(bucket)
                os.unlink(path)
            except OSError as e:
                return 200, {"ok": False, "stage": "persist",
                             "error": f"could not delete: {e}"}
            sidecar = _confined(_projects_dir(cfg), f"{pid}.index")
            if sidecar and os.path.isfile(sidecar):
                try:
                    os.unlink(sidecar)
                except OSError:
                    pass
    return 200, {"ok": True, "stage": "done", "id": pid, "deleted": True}
