"""One checkable freshness model for scratch builds and project targets."""
from __future__ import annotations

import json
import os

from rsi_core import serve_mode
from rsi_core.io import atomic_write_json
from .. import versions, __version__
from ..names import is_twin, kernel_of
from ..occupancy import canon_arch
from . import demo_state
from .validate import _boundary_catalog, _req_name, _validated_arch, ktime_check_asked


def state(reasons=()) -> dict:
    return {"stale": bool(reasons), "reasons": list(reasons)}


def reason(code: str, text: str) -> dict:
    return {"code": code, "text": text}


# Each reason is a sentence about the build, which the page's notice puts after "Out of date:".
PIPELINE_TEXT = "It was built by another version of CUDA Explorer."
SETTINGS_TEXT = "Its compiler settings changed after it was built."
TREE_TEXT = "The saved files are newer than this build."
# worded as the readers that compile the source again word it (expect_version.source_not_built)
BESIDE_TEXT = "{}, as after another build, or an edit, rewrote that file since."
# a run of a kernel whose saved edit failed to compile is refused in these words, by
# the serve and the page alike, because a run must match the source on screen.
DOES_NOT_COMPILE = "Your edit doesn't compile, so there's nothing to run yet. Fix the error, or Restore original."
# The same without an original to restore, for a project target or a kernel that is no tutorial's copy.
FIX_THE_ERROR = "Your edit doesn't compile, so there's nothing to run yet. Fix the error."
# <workdir>/<name>/ holds the hash of what the failed build compiled, and its settings, after a compile failure. It is
# state, not a cache: the gate reads it only while both are unchanged and the build is behind its source.
FAILED = "compile_failed.json"


def _selected_arch(cfg, gpu_type=None, selected=None):
    """The arch a build for ``gpu_type`` targets now. ``selected`` is one answer's dict of the
    arches it already looked up, by GPU type, because every row of a listing reads the same
    catalog for the same answer."""
    if selected is not None and gpu_type in selected:
        return selected[gpu_type]
    # cfg.arch is also the cold-catalog compile fallback. Without a selected GPU or a
    # catalog it says nothing about where this build will run; ordinary preflight still
    # checks the actual cubin against the eventual boundary before dispatch.
    if not (gpu_type or getattr(cfg, "gpu_type", None) or getattr(cfg, "compile_only", None)) \
            and _boundary_catalog() is None:
        arch = None
    else:
        arch = _validated_arch({"gpu_type": gpu_type} if gpu_type else {}, cfg)[0]
    if selected is not None:
        selected[gpu_type] = arch
    return arch


def arch_reason(cfg, arch, *, gpu_type=None, want_arch=False, selected=None):
    if serve_mode.cpu_only():
        return None
    want = want_arch
    if want is False:
        want = _selected_arch(cfg, gpu_type, selected)
    have, want = canon_arch(arch), canon_arch(want)
    if have and want and have != want:
        return reason("arch_changed", "It was built for another GPU architecture.")
    return None


def _keeps_own_arch(row: dict) -> bool:
    """Whether ``row`` is a starting kernel still built for the arch its manifest row names."""
    from ..starting_kernels import own_arch
    return own_arch(str(row.get("file", ""))[:-5], row.get("arch")) is not None


def project_state(cfg, built: dict, revision, *, gpu_type=None, pid=None, tid=None,
                  request_gpu_type=None, architecture=True, tree=None, selected=None, tree_sha=None) -> dict:
    """``tree`` is the tree record to hold the target's tree to, read from disk without one.
    ``selected`` is one answer's arches by GPU type (:func:`_selected_arch`), and ``tree_sha`` the digest
    a tree file is read through (:func:`scratch_state`)."""
    reasons = []
    if built.get("built_revision") and built["built_revision"] != revision:
        reasons.append(reason("source_changed", "The project's source is newer than this build."))
    selected_gpu = request_gpu_type or gpu_type
    want = False
    if architecture and pid and tid and not serve_mode.cpu_only():
        from .project2 import _target_want_arch
        from .project2_store import artifact_name
        want = _selected_arch(cfg, selected_gpu, selected)
        want = _target_want_arch(cfg, pid, tid, artifact_name(pid, tid), built, want, bool(request_gpu_type))
    arch = arch_reason(cfg, built.get("arch"), gpu_type=selected_gpu, want_arch=want) if architecture else None
    if arch:
        reasons.append(arch)
    if built.get("pipeline_version") and built["pipeline_version"] != __version__:
        reasons.append(reason("pipeline_changed", PIPELINE_TEXT))
    if pid and tid:
        from .project2_store import artifact_name, _effective_nvcc_flags, _effective_unroll
        name = artifact_name(pid, tid)
        try:
            changed = ("nvcc_flags" in built and list(built.get("nvcc_flags") or []) != _effective_nvcc_flags(cfg, name))
            changed |= ("unroll_mode" in built and (built.get("unroll_mode") or None) != _effective_unroll(cfg, name))
            if changed:
                reasons.append(reason("build_settings_changed", SETTINGS_TEXT))
        except (OSError, ValueError):
            pass  # the normal build operation reports the unreadable settings
        from . import tree_record
        doc = tree if tree is not None else tree_record.read(cfg.workdir, name)
        if doc is not None:
            from .project2 import _tree_drift
            if _tree_drift(cfg, name, built, doc, tree_sha or tree_record.content_sha):
                reasons.append(reason("source_changed", TREE_TEXT))
        reasons = _broken(cfg, name, reasons, revision, restore=False)
    return state(reasons)


def target_status(fresh: dict, status: str) -> str:
    """A built project target's status from its freshness: "error" while its saved edit does not compile, which a
    rebuild would not fix and is never called stale, "stale" while it is otherwise out of date, else
    ``status``."""
    if any(r["code"] == "edit_does_not_compile" for r in fresh["reasons"]):
        return "error"
    return "stale" if fresh["stale"] else status


def scratch_state(cfg, row: dict, *, gpu_type=None, architecture=True, tree=None,
                  selected=None, tree_sha=None) -> dict:
    """A build is stale only when its own source, settings, pipeline or GPU changed. A tutorial's
    different original remains measurable. ``tree`` supplies a pending build's recorded
    source tree; without it, read the finished build's record from disk. ``selected`` is one
    answer's arches by GPU type (:func:`_selected_arch`). ``tree_sha`` reads a tree file's digest:
    a catalog listing passes tree_record.stat_sha, and a gate reads the bytes (tree_record.content_sha)."""
    reasons = []
    if architecture and row.get("compiled") and row.get("origin") != "import":
        # a starting kernel with an arch of its own (a B200 demo) is right as it is on every workspace: a run's own
        # GPU lock says what it needs, and a rebuild for the workspace's GPU could only fail
        arch = None if _keeps_own_arch(row) else arch_reason(
            cfg, row.get("arch"), gpu_type=gpu_type, selected=selected)
        if arch:
            reasons.append(arch)
    pipeline = row.get("pipeline_version")
    if isinstance(pipeline, str) and pipeline != __version__:
        reasons.append(reason("pipeline_changed", PIPELINE_TEXT))
    name = str(row.get("file", ""))[:-5]
    have = row.get("working_source_sha256")
    # Only a build that recorded its working source is compared with it, so no other row reads one.
    saved = working_source(cfg, name) if have else None
    if saved is not None and have and demo_state.source_sha256(saved) != have:
        reasons.append(reason("source_changed", "The saved source is newer than this build."))
    from . import tree_record
    record = tree if tree is not None else tree_record.read(cfg.workdir, name)
    if record and "source" not in record and tree_record.moved(
            cfg.workdir, name, os.path.join(cfg.workdir, name, "tree"), record.get("cubin_sha256"),
            record, tree_sha or tree_record.content_sha):
        reasons.append(reason("source_changed", TREE_TEXT))
    elif record and "source" in record and os.path.basename(name) == name and name:
        # the headers a single-file build read beside its source, which its compile depends on as
        # much as on the source itself
        # A file that changed while the build ran leaves the cubin holding either text, so the build
        # is out of date until a build settles it. A build whose scan could not say what it read,
        # or a put-back that does not keep it, is held to its source alone (docs/STALENESS.md).
        refused = record.get("refuse")
        if isinstance(refused, str) and tree_record.about_beside(refused):
            reasons.append(reason("source_changed", refused + "."))
        else:
            moved = tree_record.beside_moved(os.path.join(cfg.workdir, name), record, _regular_digest)
            if moved:
                reasons.append(reason("source_changed", BESIDE_TEXT.format(moved)))
    recipe = row.get("build_request") or {}
    if "settings" in recipe:
        from . import launch_spec
        try:
            current = launch_spec.build_view(launch_spec.load_store(cfg.workdir, name))
            if recipe["settings"] != current:
                reasons.append(reason("build_settings_changed", SETTINGS_TEXT))
        except (OSError, ValueError):
            pass
    return state(_broken(cfg, name, reasons, restore=bool(row.get("demo"))))


def _regular_digest(path: str) -> str:
    """The memo's stat-keyed digest of a regular file. Anything else, such as a FIFO or a device put
    where a header was, raises OSError and so reads as unreadable, because opening it could block the
    serve's main process, which decorates every catalog row."""
    import stat
    from .buildmemo import file_digest_cached
    if not stat.S_ISREG(os.stat(path).st_mode):
        raise OSError(f"{os.path.basename(path)} is not a regular file")
    return file_digest_cached(path)


def working_source(cfg, name):
    """A saved single-file source before the inline-SASS rewrite, when one exists."""
    if not name or os.path.basename(name) != name:
        return None
    root = os.path.realpath(cfg.workdir)
    stem = os.path.join(root, name, name + ".cu")
    path = stem + ".orig" if os.path.isfile(stem + ".orig") else stem
    if not os.path.realpath(path).startswith(root + os.sep):
        return None
    try:
        if os.path.getsize(path) <= demo_state.ARTIFACT_READ_MAX:
            with open(path, encoding="utf-8") as f:
                return f.read()
    except (OSError, UnicodeError):
        pass
    return None


def _compiled(cfg, name, revision=None):
    """The hash of what a build of ``name`` compiles now: its saved single source, its source tree, the files beside
    a single source that its last good build read (_beside_now) and, for a project target, the project revision. None
    when the tree cannot be read."""
    text = working_source(cfg, name)
    tree = os.path.join(cfg.workdir, name, "tree")
    from . import tree_record
    try:
        files = tree_record.digest(tree) if os.path.isdir(tree) else None
    except OSError:
        return None
    parts = [None if text is None else demo_state.source_sha256(text), files, revision]
    beside = _beside_now(cfg, name)
    if beside:
        parts.append(beside)    # only then, so a failure recorded earlier for a kernel with none still matches
    return demo_state.source_sha256(json.dumps(parts, sort_keys=True))


def _beside_now(cfg, name) -> dict:
    """{relpath: sha256, or None when unreadable} now, of each file beside the single source ``name`` that its last
    good build read, such as ``inc/op.cuh`` (its record's ``beside`` files). A failed build leaves that record as it
    was, so a failure and every freshness check after it hash the same files, and a header fixed since the failure no
    longer hashes as the edit that failed, which is out of date rather than broken. A file it would reach
    outside the source's directory reads as unreadable."""
    from . import tree_record
    if not name or os.path.basename(name) != name:
        return {}
    here = os.path.realpath(os.path.join(cfg.workdir, name))
    out = {}
    for rel in tree_record.beside(cfg.workdir, name) or ():
        path = os.path.join(here, rel)
        try:
            if not os.path.realpath(path).startswith(here + os.sep):
                raise OSError(f"{rel} is not beside the source")
            out[rel] = _regular_digest(path)
        except OSError:
            out[rel] = None
    return out


def _broken(cfg, name, reasons, revision=None, *, restore) -> list:
    """``reasons`` with the build's source changes said as one edit that does not compile, while what a build of
    ``name`` compiles now, and its settings, are what its last build failed to compile. ``restore``
    says the item has an original to restore, a tutorial's."""
    if not any(r["code"] == "source_changed" for r in reasons):
        return reasons
    from . import launch_spec
    try:
        with open(os.path.join(cfg.workdir, name, FAILED), encoding="utf-8") as f:
            failed = json.load(f)
        settings = launch_spec.build_view(launch_spec.load_store(cfg.workdir, name))
    except (OSError, ValueError):
        return reasons
    compiled = _compiled(cfg, name, revision)
    if not isinstance(failed, dict) or compiled is None or failed.get("compiled") != compiled \
            or failed.get("settings") != settings:
        return reasons
    out = [r for r in reasons if r["code"] != "source_changed"]
    return [reason("edit_does_not_compile", DOES_NOT_COMPILE if restore else FIX_THE_ERROR)] + out


def note_build(cfg, name, payload, revision=None) -> None:
    """Under the build lock, a compile failure records the hash of what the build compiled and its settings, and a
    success clears it. An arch refusal is the GPU's, not the edit's. ``revision`` is a project target's revision."""
    if not isinstance(payload, dict):
        return
    path = os.path.join(cfg.workdir, name, FAILED)
    if payload.get("ok") is True:
        try:
            os.unlink(path)
        except OSError:
            pass
        return
    if not (payload.get("ok") is False and payload.get("stage") == "compile" and not payload.get("arch_refused")):
        return
    compiled = _compiled(cfg, name, revision)
    if compiled is None:
        return
    from . import launch_spec
    try:
        settings = launch_spec.build_view(launch_spec.load_store(cfg.workdir, name))
        # no fsync: written by a failed build
        atomic_write_json(path, {"compiled": compiled, "settings": settings}, fsync=False)
    except (OSError, ValueError):
        pass  # the gate then says the saved edit is not built yet, which is still true


def decorate(cfg, rows: list, project_freshness=None, *, gpu_type=None, architecture=True,
             selected=None, version_ids=None, tree_sha=None) -> None:
    """Give each row its freshness and its build's version. ``selected`` is the answer's arches by GPU
    type (:func:`_selected_arch`), and ``version_ids`` every ``<name>.json`` alias's stored version
    (versions.artifact_paths), read once for the whole answer; a row it does not hold reads its own.
    ``tree_sha`` as :func:`scratch_state` takes it."""
    demo_state.decorate(cfg.data_dir, rows)
    selected = {} if selected is None else selected
    for row in rows:
        name = str(row.get("file", ""))[:-5]
        row["freshness"] = (project_freshness or {}).get(name) or scratch_state(
            cfg, row, gpu_type=gpu_type, architecture=architecture, selected=selected, tree_sha=tree_sha)
        row["stale"] = row["freshness"]["stale"]
        if _keeps_own_arch(row):
            row["own_arch"] = True      # the page judges the arch again against a person's own GPU (staleness.js)
        alias = name + ".json"
        row["build_version_id"] = (version_ids[alias] if version_ids is not None and alias in version_ids
                                   else versions.alias_version_id(cfg.data_dir, alias))
    by_name = {str(r.get("file", ""))[:-5]: r for r in rows}
    for name, row in by_name.items():
        kernel = kernel_of(name)
        if is_twin(name) and kernel in by_name:
            parent = by_name[kernel]
            inherited = list(parent["freshness"]["reasons"])
            origin = row.get("ref_origin") or {}
            if origin.get("name") == kernel and origin.get("memo_key") and parent.get("build_memo_key") \
                    and origin["memo_key"] != parent["build_memo_key"]:
                inherited.append(reason("source_changed", "Its reference build inputs changed."))
            own = [r for r in row["freshness"]["reasons"] if r["code"] != "arch_changed"]
            if architecture and canon_arch(row.get("arch")) != canon_arch(parent.get("arch")):
                own.append(reason("arch_changed", "It was built for another GPU architecture."))
            row["freshness"] = state(own + [r for r in inherited if r not in own])
            row["stale"] = row["freshness"]["stale"]


def _pending_reasons(cfg, name: str) -> list:
    """The reasons a finished build of what ``name``'s pending phased build compiled would be out
    of date now, judged from the record its marker keeps; none without a pending build. A marker
    without that record refuses, since nothing then says what the build compiled."""
    from . import phased
    marker = phased.read_pending(cfg.workdir, name)
    if not isinstance(marker, dict):
        return []
    record = marker.get("record")
    from .project2_store import artifact_project_of, _load_project2, revision_of
    # a project target's marker names its project, as a first build's index row does not yet
    pid, tid = marker.get("project"), marker.get("target")
    if not (isinstance(pid, str) and isinstance(tid, str)):
        pid, tid = artifact_project_of(cfg, name) or (None, None)
    if not isinstance(record, dict) or (pid and "built_revision" not in record):
        return [reason("source_changed", "Its pending build keeps no record of what it compiled.")]
    # the marker is the whole truth about its build: one without a tree record built no tree, so
    # the record on disk, another build's, is never read; a single source's names the files its
    # build read beside it, when phase A knew them (recompile_phased._beside_known)
    tree = record.get("tree") or record.get("source_record") or {}
    if pid is None:
        return scratch_state(cfg, dict(record, file=f"{name}.json"), architecture=False,
                             tree=tree)["reasons"]
    proj, err = _load_project2(cfg, pid)
    if err is not None:
        return [reason("source_changed", "Its project could not be read.")]
    return project_state(cfg, record, revision_of(proj), pid=pid, tid=tid, architecture=False,
                         tree=tree)["reasons"]


#: The verbs that measure a working build. Each refuses to measure a stale one (``refusal``), and
#: dispatch checks freshness early for the same verbs.
MEASUREMENT_OPS = frozenset({"sassrun", "trace", "ktime", "sass_trace", "profile", "bench_pair"})


def _measures_working(op: str, body: dict) -> bool:
    """Whether ``body`` measures the working build, which the freshness gate judges: a measuring op, and no
    frozen view or check."""
    if op not in MEASUREMENT_OPS \
            or body.get("version_id") or body.get("check_only") \
            or ktime_check_asked(body) or body.get("plan_only") is True or body.get("dry_run") is True:
        return False
    return not (op == "bench_pair" and all(isinstance(body.get(k), dict) and body[k].get("version_id")
                                           for k in ("a", "b")))


def refusal(cfg, op: str, body: dict, *, architecture=True):
    """A measurement never silently consumes a stale working build. Frozen views are explicit."""
    if not _measures_working(op, body):
        return None
    from ..launch.records import index_row
    if not isinstance(body.get("name"), str):
        return None
    # the kernel the handler measures, so a padded or path-like spelling never skips
    # the gate
    name, bad = _req_name(body)
    if bad is not None:
        return None
    from . import phased
    if body.get("phase_a"):
        # a run of a pending phased build's own cubin, asked for or converted by the fast gate:
        # admitted only while a finished build of what it compiled would be fresh
        reasons = (_pending_reasons(cfg, name)
                   if name and os.path.basename(name) == name and not name.startswith(".") else [])
        if not reasons:
            return None
        return 409, {"ok": False, "stage": "request", "code": "stale_build", "name": name,
                     "error": "This build is out of date because a newer edit superseded the "
                              "pending phased build.",
                     "hint": f"build {name} again, which builds the source as it is now",
                     "freshness": state(reasons)}
    row = index_row(cfg.data_dir, name)
    if not row:
        return None
    from .project2_store import artifact_project_of, _load_project2, _load_pindex, revision_of
    prov = artifact_project_of(cfg, name)
    tutorial = None   # the tutorial copy a restore takes back to its original
    twin = is_twin(name)
    if prov is None and twin:
        prov = artifact_project_of(cfg, kernel_of(name))
    if prov:
        pid, tid = prov
        proj, err = _load_project2(cfg, pid)
        if err is not None:
            return err
        built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
        fresh = project_state(cfg, built, revision_of(proj), gpu_type=proj.get("gpu_type"),
                              pid=pid, tid=tid, request_gpu_type=body.get("gpu_type"),
                              architecture=architecture)
        if architecture and twin and canon_arch(row.get("arch")) != canon_arch(built.get("arch")):
            fresh = state(fresh["reasons"] + [reason("arch_changed", "It was built for another GPU architecture.")])
        if twin:
            parent = index_row(cfg.data_dir, kernel_of(name)) or {}
            origin = row.get("ref_origin") or {}
            if origin.get("memo_key") and parent.get("build_memo_key") and origin["memo_key"] != parent["build_memo_key"]:
                fresh = state(fresh["reasons"] + [reason("source_changed", "Its reference build inputs changed.")])
    else:
        parent = index_row(cfg.data_dir, kernel_of(name)) if twin else None
        # Request-specific GPU selection must not change a catalog row shared by readers.
        rows = [dict(parent), dict(row)] if parent else [dict(row)]
        decorate(cfg, rows, gpu_type=body.get("gpu_type"), architecture=architecture)
        fresh = rows[-1]["freshness"]
        # a twin's tutorial is its kernel's
        tutorial = str(rows[0]["file"])[:-5] if rows[0].get("demo") else None
    broken = next((r for r in fresh["reasons"] if r["code"] == "edit_does_not_compile"), None)
    if broken:
        # no hint: the page shows a refusal's hint, and the page names no commands (help "loop" covers agents)
        out = {"ok": False, "stage": "request", "code": "edit_does_not_compile", "name": name,
               "error": broken["text"], "freshness": fresh}
        if tutorial:
            out["restore"] = {"op": "rebuild", "items": [{"name": tutorial}], "original": "restore"}
        return 409, out
    if not fresh["stale"]:
        return None
    out = {"ok": False, "stage": "request", "code": "stale_build", "name": name,
           "error": "This build is out of date. Rebuild it before measuring.", "freshness": fresh}
    owner = name
    pending = phased.read_pending(cfg.workdir, name)
    if pending is None and twin:
        # a reference twin is out of date with its kernel, whose window it shares
        owner = kernel_of(name)
        pending = phased.read_pending(cfg.workdir, owner)
    if pending is not None:
        # a rebuild would only open a new window, so say how to close this one
        out.update(error="This build is out of date because a phased build has written its source "
                         "and its upgrade has not landed.", hint=phased.upgrade_hint(owner, pending))
    return 409, out
