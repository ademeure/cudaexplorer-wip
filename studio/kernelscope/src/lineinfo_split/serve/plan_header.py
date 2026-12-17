"""/api/plan_header and /api/plan_header_clone: the header module a python plan
may import (docs/LAUNCH_PLAN.md).

A plan saying ``HEADER = "dsv4_common"`` then ``import dsv4_common`` gets that
module run just before its body in the same sandboxed subprocess
(``plan_eval.load_header``): no new execution surface. A local copy in
``<workdir>/<artifact>/plans/<name>.py`` shadows the shared
``<workdir>/plan_headers/<name>.py``; clone makes one and refuses if it exists.
A save keeps the old text as ``<name>.py.prev``.

A header is code every importing plan runs, so only a caller allowed local
python may write one: an agent, a non-loopback request or
trust.local_python=never gets 403. Names match ``plan_eval.HEADER_NAME_RE``, the
store is created by ``_checked_dir``, and symlinked header files are never read
or written.
"""
from __future__ import annotations

import os
import time
from typing import Optional, Tuple

from ..plan_eval import HEADER_NAME_RE, PlanError, header_name
from . import plan_files, plan_names
from .validate import _OpConfig, _checked_dir, _ms, unknown_keys

HEADERS_DIRNAME = "plan_headers"
# plan files a `used_by` scan reads before it stops counting
MAX_SCAN_PLANS = 4000

# closed vocabulary: a typo is refused, never ignored
HEADER_REQ_KEYS = frozenset({"name", "function", "project", "target",
                             "header", "source", "scope"})
# a clone copies the shared header: no `source`, no `scope`
HEADER_CLONE_KEYS = frozenset({"name", "function", "project", "target", "header"})

SCOPES = ("local", "shared")


def _req400(msg: str) -> Tuple[int, dict]:
    return 400, {"ok": False, "stage": "request", "error": msg}


def shared_dir(cfg: _OpConfig, create: bool = False):
    """``<workdir>/plan_headers`` -> ``(path, None)`` or ``(None, reason)``;
    missing is fine, a symlink refuses. ``create=False`` only checks."""
    path = os.path.join(cfg.workdir, HEADERS_DIRNAME)
    if not create:
        if os.path.islink(path):
            return None, (f"refusing the header store {HEADERS_DIRNAME!r}: "
                          "it is a symlink")
        return path, None
    return _checked_dir(cfg.workdir, HEADERS_DIRNAME, "header store",
                        "the server workdir")


def eval_header_dirs(cfg: _OpConfig, plan_dir: str) -> list:
    """The plan's directory, then the shared store unless it cannot be trusted."""
    dirs = [plan_dir]
    d, why = shared_dir(cfg)
    if d is not None and not why:
        dirs.append(d)
    return dirs


def _file_of(d: Optional[str], name: str) -> Optional[str]:
    return None if not d else os.path.join(d, name + ".py")


def _is_file(path: Optional[str]) -> bool:
    return bool(path) and os.path.isfile(path) and not os.path.islink(path)


def resolve(cfg: _OpConfig, sub: Optional[dict], name: str) -> dict:
    """``{name, path_kind, path, local_path, shared_path[, blocked]}``, with
    ``path_kind`` local, shared or missing. ``blocked`` names an existing path
    that is not a plain file, which the evaluator refuses rather than skip."""
    local = _file_of(sub.get("dir") if sub else None, name)
    sd, _why = shared_dir(cfg)
    shared = _file_of(sd, name)
    blocked = [p for p in (local, shared)
               if p and os.path.lexists(p) and not _is_file(p)]
    if _is_file(local):
        kind, path = "local", local
    elif _is_file(shared):
        kind, path = "shared", shared
    else:
        kind, path = "missing", None
    out = {"name": name, "path_kind": kind, "path": path,
           "local_path": local, "shared_path": shared}
    if blocked:
        out["blocked"] = blocked[0]
    return out


def _under(root: str, path: str) -> bool:
    """Real-path containment, catching a symlink at any component."""
    try:
        r = os.path.realpath(root)
        p = os.path.realpath(path)
    except OSError:
        return False
    return p == r or (p + os.sep).startswith(r + os.sep)


def _plan_dirs(cfg: _OpConfig):
    """``<workdir>/*/plans`` and the project plan stores, each resolving inside
    its root (a planted symlink must not widen the scan)."""
    out = []
    roots = [(cfg.workdir, "plans"),
             (os.path.join(getattr(cfg, "data_dir", "") or "", "projects"),
              None)]
    for root, sub in roots:
        if not root:
            continue
        try:
            entries = sorted(os.listdir(root))
        except OSError:
            continue
        for name in entries:
            if sub and name == HEADERS_DIRNAME:
                continue
            if sub is None and not name.endswith(".plans"):
                continue
            if os.path.islink(os.path.join(root, name)):
                continue
            d = os.path.join(root, name, sub) if sub \
                else os.path.join(root, name)
            if os.path.islink(d) or not os.path.isdir(d):
                continue
            if not _under(root, d):
                continue
            out.append(d)
    return out


def used_by(cfg: _OpConfig, name: str) -> int:
    """Saved python plans declaring this header, read from the files (at most
    ``MAX_SCAN_PLANS``); an unparsable plan declares none."""
    seen = 0
    read = 0
    for d in _plan_dirs(cfg):
        try:
            files = sorted(os.listdir(d))
        except OSError:
            continue
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(d, fn)
            if not _is_file(path):
                continue
            read += 1
            if read > MAX_SCAN_PLANS:
                return seen
            src = plan_names._read_text(path)
            if src is None or name not in src:
                continue          # most plans never say it
            try:
                if header_name(src) == name:
                    seen += 1
            except PlanError:
                continue                 # a broken HEADER line is not a use
    return seen


def info(cfg: _OpConfig, sub: Optional[dict], name: str) -> dict:
    """Where the header is and how many plans declare it."""
    out = resolve(cfg, sub, name)
    out["used_by"] = used_by(cfg, name)
    out["exists"] = out["path_kind"] != "missing"
    return out


def _header_arg(body: dict):
    """``body['header']`` -> ``(name|None, refusal)``."""
    v = body.get("header")
    if v is None:
        return None, None
    if not isinstance(v, str) or not HEADER_NAME_RE.match(v):
        return None, _req400(
            "'header' must be a header name: a lower-case letter first, then "
            "lower-case letters, digits or '_' (64 characters at most)")
    return v, None


def _scope_arg(body: dict):
    v = body.get("scope")
    if v is None:
        return None, None
    if v not in SCOPES:
        return None, _req400(f"'scope' must be one of {list(SCOPES)} "
                             f"(got {v!r})")
    return v, None


def _subject(cfg: _OpConfig, body: dict, op: str = "plan_header",
             keys=HEADER_REQ_KEYS):
    """``(sub|None, refusal)``; a bare ``header`` names no plan (the shared
    store is editable alone). ``op`` and ``keys`` shape the refusal."""
    if not isinstance(body, dict):
        return None, _req400("the request body must be a JSON object")
    err = unknown_keys(body, keys, op)
    if err is not None:
        return None, err
    if not body.get("function") and not body.get("name") \
            and not body.get("project"):
        return None, None
    return plan_files.subject_of(cfg, body, keys=keys, op=op)


def _declared_by(sub: dict):
    """The subject plan's declared header -> ``(name|None, refusal)``; a
    missing plan, a toml plan or a bad declaration refuses by name."""
    fmt = plan_files.plan_format_of(sub)
    if fmt is None:
        return None, (200, {"ok": False, "stage": "request",
                            "error": f"no plan file for {sub['label']} — save "
                                     "the plan first, or name the header with "
                                     "'header'"})
    if fmt != "python":
        return None, (200, {"ok": False, "stage": "request",
                            "error": f"the plan for {sub['label']} is a "
                                     f"{fmt} plan; a header module belongs to "
                                     "a python plan (toml is data, it imports "
                                     "nothing)"})
    path, _rj, _h5 = plan_files.plan_paths(sub, fmt)
    src = plan_names._read_text(path)
    try:
        return header_name(src or ""), None
    except PlanError as e:
        return None, (200, {"ok": False, "stage": e.stage, "error": str(e)})


def _name_for(cfg: _OpConfig, sub: Optional[dict], body: dict):
    """``(name, refusal)`` from the body or the plan's declaration. Both must
    agree: a mismatch means the plan changed under an open editor."""
    name, err = _header_arg(body)
    if err is not None:
        return None, err
    if name is not None:
        if sub is None:
            return name, None
        declared, derr = _declared_by(sub)
        if derr is not None:
            return None, derr
        if declared != name:
            return None, (200, {
                "ok": False, "stage": "request",
                "error": f"the plan for {sub['label']} declares "
                         + (f"HEADER = {declared!r}" if declared
                            else "no header module")
                         + f", not {name!r} — reload the plan (its header "
                           "changed), or drop 'header' to follow it"})
        return name, None
    if sub is None:
        return None, _req400(
            "name the header ('header') or the plan that declares one "
            "('name' + 'function', or 'project' + 'function')")
    declared, derr = _declared_by(sub)
    if derr is not None:
        return None, derr
    if not declared:
        return None, (200, {
            "ok": False, "stage": "request",
            "error": f"the plan for {sub['label']} declares no header "
                     "module — add HEADER = \"<name>\" to it, or name the "
                     "header with 'header'"})
    return declared, None


def _prev_path(path: str) -> str:
    return path + ".prev"


def _local_write_check(sub: dict, name: str):
    """A refusal when a local header would overwrite a plan file, else None."""
    stem = sub.get("stem")
    if name == stem:
        return (200, {"ok": False, "stage": "request",
                      "error": f"{name}.py is this plan's own file — a header "
                               "needs another name"})
    path = os.path.join(sub["dir"], name + ".py")
    for ext in (".resolved.json", ".inputs.h5", ".toml", ".py.prev",
                ".grants.json"):
        if os.path.isfile(os.path.join(sub["dir"], name + ext)):
            return (200, {
                "ok": False, "stage": "request",
                "error": f"{name}.py in {sub['dir']} is a PLAN file (it has "
                         f"{name}{ext} beside it) — a header needs another "
                         "name"})
    src = plan_names._read_text(path)
    if src and _defines_init(src):
        return (200, {"ok": False, "stage": "request",
                      "error": f"{path} defines init_once()/init(): it is a "
                               "plan, not a header — pick another header "
                               "name"})
    return None


def _defines_init(src: str) -> bool:
    """Whether the text defines top-level ``init_once()``/``init()``, the mark
    of a plan (plan_eval.load_python_state)."""
    import ast
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name in ("init_once", "init") for n in tree.body)


def _write_refusal(cfg: _OpConfig, what: str):
    """``(403, refusal)`` for a caller the trust gate refuses
    (providers.principal_refusal), else None: a header runs as whoever evaluates
    the importing plan, so an agent's header would run as the human."""
    from . import providers
    refusal = providers.principal_refusal(cfg, what=what)
    if refusal is None:
        return None
    return 403, dict(refusal, saved=False, code="plan_trust",
                     error=refusal["error"] + " — nothing was written")


def _save(path: str, text: str):
    """Write a header keeping one ``.prev``; an unwritable .prev refuses the
    save, since the undo copy is the point."""
    old = plan_names._read_text(path)
    if old is None and os.path.lexists(path):
        # existing but unreadable: overwriting would lose text no .prev holds
        return (200, {"ok": False, "stage": "persist",
                      "error": f"{path} exists but cannot be read as UTF-8 "
                               "text (a symlink, or other bytes) — the save "
                               "was refused; move that file aside first"})
    if old is not None:
        try:
            plan_files.write_text(_prev_path(path), old)
        except OSError as e:
            return (500, {"ok": False, "stage": "persist",
                          "error": f"cannot keep the old header as "
                                   f"{os.path.basename(_prev_path(path))}: "
                                   f"{e} — the save was refused"})
    try:
        plan_files.write_text(path, text)
    except OSError as e:
        return (500, {"ok": False, "stage": "persist",
                      "error": f"cannot write the header file: {e}"})
    return None


def _payload(cfg: _OpConfig, sub: Optional[dict], name: str,
             with_source: bool = True) -> dict:
    h = info(cfg, sub, name)
    out = {"ok": True, "stage": "done", "header": h,
           "name": name, "path": h["path"], "path_kind": h["path_kind"],
           "used_by": h["used_by"], "exists": h["exists"]}
    if sub is not None:
        out["subject"] = {k: sub[k] for k in ("kind", "name", "function",
                                              "label") if k in sub}
    if h.get("blocked"):
        out.setdefault("notes", []).append(
            f"{h['blocked']} exists but is a symlink or not a plain file; the "
            "evaluator refuses it — move it aside")
    if with_source:
        out["source"] = plan_names._read_text(h["path"]) if h["path"] else None
        if h["path"] and out["source"] is None:
            out.setdefault("notes", []).append(
                f"{h['path']} exists but cannot be read as UTF-8 text")
    prev = _prev_path(h["path"]) if h["path"] else None
    if prev and os.path.isfile(prev) and not os.path.islink(prev):
        out["previous"] = prev
    return out


def _op_plan_header(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Read or save the header module.

      {header}                      -> read the shared header
      {name, function}              -> read the header the plan declares
      {..., source[, scope]}        -> save it (scope: shared | local)

    A save keeps the old text as ``<name>.py.prev``. ``scope`` defaults to
    where the header already is: a plan with its own copy edits that copy,
    everything else edits the shared file.
    """
    t0 = time.monotonic()
    sub, err = _subject(cfg, body)
    if err is not None:
        return err
    name, err = _name_for(cfg, sub, body)
    if err is not None:
        return err
    scope, err = _scope_arg(body)
    if err is not None:
        return err
    src = body.get("source")
    if src is None:
        if scope is not None:
            return _req400("'scope' names where to SAVE — a read follows the "
                           "plan's own copy first, then the shared store")
        out = _payload(cfg, sub, name)
        out["elapsed_ms"] = _ms(t0)
        return 200, out
    verr = plan_files.validate_source(src)
    if verr is not None:
        return verr
    werr = _write_refusal(cfg, f"the plan header {name}.py")
    if werr is not None:
        return werr
    where = resolve(cfg, sub, name)
    if scope is None:
        scope = "local" if where["path_kind"] == "local" else "shared"
    if scope == "local":
        if sub is None:
            return _req400("a local header belongs to one plan — name it with "
                           "'name' + 'function' (or 'project' + 'function')")
        cerr = _local_write_check(sub, name)
        if cerr is not None:
            return cerr
        path = where["local_path"]
    else:
        d, why = shared_dir(cfg, create=True)
        if why is not None:
            return 500, {"ok": False, "stage": "persist", "error": why}
        path = _file_of(d, name)
    serr = _save(path, src)
    if serr is not None:
        return serr
    out = _payload(cfg, sub, name)
    out["saved"] = True
    out["scope"] = scope
    if scope == "shared" and out["path_kind"] == "local":
        # a local clone shadows what was just written
        out.setdefault("notes", []).append(
            f"saved the shared {name}.py, but this plan has its own copy at "
            f"{out['path']} — the plan keeps running that one")
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _op_plan_header_clone(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Copy the shared header into the plan's own directory.

    After a clone the plan reads its private copy and the shared file can
    change without touching it. A plan that already has a copy is refused
    by name — a clone never overwrites."""
    t0 = time.monotonic()
    if isinstance(body, dict) and body.get("source") is not None:
        return _req400("a clone copies the shared header — it takes no "
                       "'source' (save it with /api/plan_header)")
    sub, err = _subject(cfg, body, op="plan_header_clone", keys=HEADER_CLONE_KEYS)
    if err is not None:
        return err
    if sub is None:
        return _req400("a clone needs the plan that gets the copy — name it "
                       "with 'name' + 'function' (or 'project' + 'function')")
    name, err = _name_for(cfg, sub, body)
    if err is not None:
        return err
    werr = _write_refusal(cfg, f"the plan header {name}.py")
    if werr is not None:
        return werr
    # first: may a local file of this name exist beside the plan files?
    cerr = _local_write_check(sub, name)
    if cerr is not None:
        return cerr
    where = resolve(cfg, sub, name)
    if where["path_kind"] == "local":
        return 200, {"ok": False, "stage": "request",
                     "error": f"{sub['label']} already has its own {name}.py "
                              f"at {where['local_path']} — edit that file, or "
                              "delete it to follow the shared one again"}
    if where["path_kind"] == "missing":
        return 200, {"ok": False, "stage": "request",
                     "error": f"there is no shared {name}.py to clone "
                              f"(looked in {where['shared_path']}) — save the "
                              "header first"}
    text = plan_names._read_text(where["shared_path"])
    if text is None:
        return 500, {"ok": False, "stage": "persist",
                     "error": f"cannot read {where['shared_path']}"}
    try:
        plan_files.write_text(where["local_path"], text)
    except OSError as e:
        return 500, {"ok": False, "stage": "persist",
                     "error": f"cannot write {where['local_path']}: {e}"}
    out = _payload(cfg, sub, name)
    out["cloned"] = True
    out["from"] = where["shared_path"]
    out["message"] = (f"{sub['label']} now uses its own copy of {name}.py "
                      f"({where['local_path']}); the shared file no longer "
                      "changes this plan")
    out["elapsed_ms"] = _ms(t0)
    return 200, out
