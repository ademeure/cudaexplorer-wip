"""The project@2 document: validation, build records, the materialized source tree and the
``project-index@1`` sidecar.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
from typing import Dict, List, Optional, Tuple

from rsi_core.io import LockRefused, locked
from rsi_core.mathmode import without_spelled_defaults

from .. import abi, items
from ..names import artifact_name  # noqa: F401  (the serve reads it here)
from .validate import _MAX_FILES as _BUILD_MAX_FILES
from . import launch_spec, phased as _phased
from .catalog_ops import category_error
from .nvcc_policy import validate_flags
from .project_ops import _ID_RE, _atomic_write, _confined, _projects_dir
from .validate import (_OpConfig, _artifact_subdir, _atomic_output, _relpath_error, _safe_dir_chain,
                       _sanitize_name)


P2_SCHEMA = "lineinfo-split/project@2"
PINDEX_SCHEMA = "lineinfo-split/project-index@1"

_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_GROUP_MAX = 64
_GROUP_RE = re.compile(r"^[^\s\x00-\x1f\x7f](?:[^\x00-\x1f\x7f]{0,%d}[^\s\x00-\x1f\x7f])?$" % (_GROUP_MAX - 2))
# sanity caps on one document (it is saved whole): a course of ~60 one-file
# lessons, or a library with a target per kernel family, fits
_MAX_FILES = _BUILD_MAX_FILES            # a saved project must also build
_MAX_FILE_BYTES = 1 << 20
_MAX_TOTAL_BYTES = 4 * 1024 * 1024
_MAX_TARGETS = 128
_MAX_DIMS = 64
_MAX_ENTRY_KEYS = 256


def _req400(msg: str) -> Tuple[int, dict]:
    return 400, {"ok": False, "stage": "request", "error": msg}


def _content_sha(text: str) -> str:
    # the write-back merge base and the pindex file_sha256 stamps must agree byte for byte
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def doc_file_sha256(proj) -> Dict[str, str]:
    """A project@2 document's ``{relpath: sha256}``: the hashes project_build's ``base_sha256``
    takes, so a client that cannot hash its text can still name the base it edited from."""
    files = proj.get("files") if isinstance(proj, dict) else None
    if not isinstance(files, dict):
        return {}
    return {rel: _content_sha(f["content"]) for rel, f in files.items()
            if isinstance(f, dict) and isinstance(f.get("content"), str)}


def validate_project2(proj: dict, *, nvcc_flags_policy: str = "safe"):
    """Strict project@2 validation -> ``(clean, None)`` or ``(None, refusal)``.

    Unknown top-level keys are rejected (custom data goes under ``extra``) so the raw editor never
    silently drops a typo.
    """
    if not isinstance(proj, dict):
        return None, _req400("'project' must be an object")
    allowed = {"schema", "id", "name", "files", "targets", "dims", "defaults", "nvcc_flags", "entries",
               "gpu_type", "notes", "extra", "category", "archived", "created_ns", "updated_ns"}
    unknown = set(proj) - allowed
    if unknown:
        return None, _req400(f"project@2: unknown top-level keys {sorted(unknown)} (put custom data under "
                             "'extra')")
    name = proj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, _req400("project.name must be a non-empty string")
    files = proj.get("files")
    if not isinstance(files, dict) or not files:
        return None, _req400("project.files must be a non-empty object {relpath: {content: str}}")
    if len(files) > _MAX_FILES:
        return None, _req400(f"project.files has {len(files)} entries; the cap is {_MAX_FILES}")
    clean_files: Dict[str, dict] = {}
    for rel, f in files.items():
        f = {"content": f} if isinstance(f, str) else f      # shorthand accepted, normalized
        why = _file_error(rel, f)
        if why:
            return None, _req400(why)
        clean_files[rel] = {"content": f["content"]}
    # the total before the include scan below, which reads every byte (a pack's project document brings
    # up to _MAX_FILES files of _MAX_FILE_BYTES); the JSON form checked at the end is never smaller
    total = sum(len(f["content"].encode("utf-8", "surrogatepass")) for f in clean_files.values())
    if total > _MAX_TOTAL_BYTES:
        return None, _req400(f"project exceeds {_MAX_TOTAL_BYTES} bytes")
    targets = proj.get("targets")
    if not isinstance(targets, list) or not targets:
        return None, _req400("project.targets must be a non-empty list of {id, main, include_dirs?}")
    if len(targets) > _MAX_TARGETS:
        return None, _req400(f"project.targets has {len(targets)} entries; the cap is {_MAX_TARGETS}")
    clean_targets: List[dict] = []
    for i, t in enumerate(targets):
        why = _target_error(i, t, clean_files, {ct["id"] for ct in clean_targets})
        if why:
            return None, _req400(why)
        clean_targets.append({"id": t["id"], "main": t["main"],
                              "include_dirs": t.get("include_dirs", ["."]),
                              **({"split": t["split"]} if t.get("split") is not None else {}),
                              **({"group": t["group"]} if t.get("group") is not None else {})})
    # Refuse an escaping #include/#embed at save time, so no document that would leak a server
    # file through the preprocessor can be stored (and build/trace/advisor read a clean one),
    # resolved through the -I dirs the targets build with.
    from .. import include_guard
    dirs = list(dict.fromkeys(d for t in clean_targets for d in target_include_dirs(t)))
    why = include_guard.refusal({rel: f["content"] for rel, f in clean_files.items()}, dirs)
    if why is not None:
        return None, (400, why)
    clean: dict = {"schema": P2_SCHEMA, "name": name.strip(), "files": clean_files, "targets": clean_targets}
    dims = proj.get("dims")
    if dims is not None:
        if not isinstance(dims, dict) or len(dims) > _MAX_DIMS:
            return None, _req400(f"project.dims must be an object with at most {_MAX_DIMS} entries")
        for k, v in dims.items():
            if isinstance(v, str) and len(v) > 128:
                return None, _req400(f"project.dims[{k!r}]: expression too long (128 chars max)")
        try:
            abi.resolve_dims(dims)         # early feedback: must resolve
        except abi.DimError as e:
            return None, _req400(f"project.dims: {e}")
        clean["dims"] = dims
    nvf = proj.get("nvcc_flags")
    if nvf is not None:
        # an install seed, user input like a build's flags (the fast-math default), validated now
        # so it cannot save and then refuse at the next build
        nvf, why = launch_spec.request_nvcc_flags(nvf)
        if why is None:
            nvf, why = validate_flags(nvf, policy=nvcc_flags_policy, label="project.nvcc_flags")
        if why is not None:
            return None, _req400(why)
        clean["nvcc_flags"] = nvf
    dflt = proj.get("defaults")
    if dflt is not None:
        why = _layer_error(dflt, ("launch", "args", "input"), "project.defaults")
        if why:
            return None, _req400(why)
        clean["defaults"] = dflt
    ents = proj.get("entries")
    if ents is not None:
        if not isinstance(ents, dict):
            return None, _req400("project.entries must be an object")
        if len(ents) > _MAX_ENTRY_KEYS:
            return None, _req400(f"project.entries has {len(ents)} keys; the cap is {_MAX_ENTRY_KEYS}")
        for ek, ev in ents.items():
            why = _layer_error(ev, ("launch", "dims", "args", "input"), f"project.entries[{ek!r}]")
            if why:
                return None, _req400(why)
        clean["entries"] = ents
    if proj.get("extra") is not None:
        if not isinstance(proj["extra"], dict):
            return None, _req400("project.extra must be an object")
        clean["extra"] = proj["extra"]
    for key in ("gpu_type", "notes"):
        v = proj.get(key)
        if v is not None:
            if not isinstance(v, str) or len(v) > (64 if key == "gpu_type" else 65536):
                return None, _req400(f"project.{key} must be a short string")
            clean[key] = v
    # Catalog fields (docs/CATALOG.md) are not build content: revision_of() leaves them out.
    cat = proj.get("category")
    why = category_error(cat)
    if why:
        return None, _req400(f"project.category: {why}")
    if isinstance(cat, str) and cat.strip():
        clean["category"] = cat.strip()
    arc = proj.get("archived")
    if arc is not None and not isinstance(arc, bool):
        return None, _req400("project.archived must be true or false")
    if arc is True:
        clean["archived"] = True
    if len(json.dumps(clean)) > _MAX_TOTAL_BYTES:
        return None, _req400(f"project exceeds {_MAX_TOTAL_BYTES} bytes")
    return clean, None


def _file_error(rel, f) -> Optional[str]:
    err = _relpath_error(rel)
    if err:
        return f"project.files: {err}"
    if not isinstance(f, dict) or not isinstance(f.get("content"), str):
        return f"project.files[{rel!r}] must be {{content: str}}"
    if set(f) - {"content"}:
        return f"project.files[{rel!r}]: unknown keys {sorted(set(f) - {'content'})}"
    nbytes = len(f["content"].encode("utf-8", "surrogatepass"))
    if nbytes > _MAX_FILE_BYTES:
        return f"project.files[{rel!r}] is {nbytes} bytes; the per-file cap is {_MAX_FILE_BYTES}"
    return None


def _target_error(i: int, t, files: dict, seen_ids: set) -> Optional[str]:
    where = f"project.targets[{i}]"
    if not isinstance(t, dict):
        return f"{where} must be an object"
    unknown = set(t) - {"id", "main", "include_dirs", "defines", "split", "group"}
    if unknown:
        return f"{where}: unknown keys {sorted(unknown)}"
    # the heading the picker and the breadcrumb list the target under (a lesson's chapter)
    grp = t.get("group")
    if grp is not None and not (isinstance(grp, str) and _GROUP_RE.match(grp)):
        return f"{where}.group must be 1-{_GROUP_MAX} printable characters, not starting or ending with a space"
    tid = t.get("id")
    if not isinstance(tid, str) or not _TARGET_ID_RE.match(tid):
        return f"{where}.id must match {_TARGET_ID_RE.pattern}"
    if tid in seen_ids:
        return f"duplicate target id {tid!r}"
    if t.get("main") not in files:
        return f"{where}.main {t.get('main')!r} is not one of project.files"
    incs = t.get("include_dirs", ["."])
    if not isinstance(incs, list) or any(d != "." for d in incs):
        # the build does not thread extra -I dirs yet: accepting them would build another TU
        return (f"{where}.include_dirs: only ['.'] is supported (the build compiles from the tree "
                "root; extra -I threading is not wired yet)")
    if t.get("defines"):
        # the build does not thread -D yet: recording them would lie about the binary
        return (f"{where}.defines is not yet supported by the build path — bake the values into "
                "the source (llm.c's defaults need none) or leave it empty")
    sp = t.get("split")
    if sp is None:
        return None
    # shape-checked so a bad save fails at save time; the recompile op validates strictly
    if not isinstance(sp, dict) or set(sp) - {"mode", "files", "builtin_reads"}:
        return f"{where}.split must be an object with only mode/files/builtin_reads keys"
    if not isinstance(sp.get("builtin_reads", True), bool):
        return f"{where}.split.builtin_reads must be a boolean"
    if sp.get("mode") not in (None, "files", "fast"):
        return f"{where}.split.mode must be 'files' or 'fast'"
    ff = sp.get("files")
    if ff is not None and (not isinstance(ff, list) or not ff or any(x not in files for x in ff)):
        return f"{where}.split.files must be a non-empty list of project.files paths"
    return None


def _is_dim(v) -> bool:
    return isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool))


def _layer_error(layer, keys, where: str) -> Optional[str]:
    """A defaults or entry layer: an object of ``keys``, a valid ``launch``, every other key an object."""
    if not isinstance(layer, dict):
        return f"{where} must be an object"
    unknown = set(layer) - set(keys)
    if unknown:
        return f"{where}: unknown keys {sorted(unknown)}"
    launch = layer.get("launch")
    if launch is not None:
        if not isinstance(launch, dict):
            return f"{where}.launch must be an object"
        unknown = set(launch) - {"grid", "block", "shmem"}
        if unknown:
            return f"{where}.launch: unknown keys {sorted(unknown)}"
        for lk, lv in launch.items():
            if not (_is_dim(lv) or (lk != "shmem" and isinstance(lv, list)
                                    and 1 <= len(lv) <= 3 and all(map(_is_dim, lv)))):
                return (f"{where}.launch.{lk} must be an int, a dim expression "
                        "string, or (grid/block) a 1-3 list of those")
    for sub in keys:
        if sub != "launch" and layer.get(sub) is not None and not isinstance(layer[sub], dict):
            return f"{where}.{sub} must be an object"
    return None


# Compile flags live only in each artifact's build record (docs/LAUNCH_SETTINGS.md), for project
# targets as for scratch kernels; a silent record compiles with the fast-math default. A project
# document's "nvcc_flags" is an install seed: a save writes it into still-silent records and drops it.
def _record_nvcc_flags(cfg, name: str):
    """The build record's flags, or None when it says nothing; a malformed store raises ValueError."""
    return launch_spec.resolved_nvcc_flags(launch_spec.build_view(launch_spec.load_store(cfg.workdir, name)))


def _effective_nvcc_flags(cfg, name: str) -> list:
    """The flags a compile uses, resolved as /api/recompile does; raises ValueError on a bad store."""
    rec = _record_nvcc_flags(cfg, name)
    return rec if rec is not None else list(launch_spec.DEFAULT_NVCC_FLAGS)


def _effective_unroll(cfg, name: str):
    return launch_spec.resolved_unroll_mode(launch_spec.build_view(launch_spec.load_store(cfg.workdir, name)))


def _seed_build_flags(flags: list) -> dict:
    """A flag list as a build-record edit, shown in the launch pane as a user would have set it."""
    fast = "--use_fast_math" in flags
    extra = [f for f in flags if f != "--use_fast_math"]
    if not fast:
        # nvcc's defaults spelled out (the --no-fast-math opt-out) are what the policy says
        extra = without_spelled_defaults(extra)
    return {"nvcc_policy": "fast_math" if fast else "default", "extra_flags": extra}


def seed_build_records(cfg: _OpConfig, pid: str, proj: dict, flags) -> Tuple[list, dict]:
    """Write ``flags`` into every target's silent build record -> ``(seeded, {name: why failed})``.

    An authored record is never overwritten; the caller keeps the seed for failed targets.
    """
    seeded: list = []
    failed: dict = {}
    if flags is None:
        return seeded, failed
    edit = _seed_build_flags(list(flags))
    policy = getattr(cfg, "nvcc_flags_policy", None)
    for t in proj.get("targets") or []:
        tid = t.get("id") if isinstance(t, dict) else None
        if not tid:
            continue
        name = artifact_name(pid, tid)
        try:
            # The target's family held from before its work dir is made, as a kernel write holds
            # it (items.heads.kernel_lock): the saved document names its targets, which the
            # request does not, so the op holds none of a new one, and a delete of the target
            # could run under the seed.
            with items.family.ensure(cfg.data_dir, name, what="the build seed"):
                why = _seed_one(cfg, name, edit, policy)
        except (OSError, ValueError, items.ItemError) as e:
            why = str(e)
        if why is None:
            seeded.append(name)
        elif why != _KEPT:
            failed[name] = why
    return seeded, failed


_KEPT = object()


def _seed_one(cfg: _OpConfig, name: str, edit, policy):
    """Seed target ``name``'s build record -> None when seeded, :data:`_KEPT` when it has an
    authored one, else why it failed."""
    adir, dir_err = launch_spec._artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return dir_err
    with launch_spec.locked_record(cfg.workdir, name, cfg) as (rec, ctl):
        if launch_spec._speaks(rec["build"]):
            ctl["write"] = False
            return _KEPT                         # authored: not a failure
        new_build, why = launch_spec.validate_build(edit, rec["build"], policy=policy)
        if why is not None:
            ctl["write"] = False
            return why
        rec["build"] = new_build
    return None


def migrate_build_seed(cfg: _OpConfig, pid: str, proj: dict, path: str) -> dict:
    """Seed a stored document's legacy ``nvcc_flags`` into its targets' silent records, once.

    Rewritten under the project's save lock from a fresh read, so a concurrent save is never rolled
    back; a target that could not take the seed keeps the key so the next load retries.
    """
    if (not isinstance(proj, dict) or proj.get("schema") != P2_SCHEMA or "nvcc_flags" not in proj):
        return proj
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(locked(path, mkdir=False))
        except LockRefused:
            return proj
        try:
            cur = json.load(open(path))
        except (OSError, ValueError):
            return proj
        if not isinstance(cur, dict) or "nvcc_flags" not in cur:
            return {k: v for k, v in proj.items() if k != "nvcc_flags"} \
                if isinstance(cur, dict) else proj
        _seeded, failed = seed_build_records(cfg, pid, cur, cur.get("nvcc_flags"))
        if failed:
            return cur
        cur = {k: v for k, v in cur.items() if k != "nvcc_flags"}
        try:
            _atomic_write(path, cur)
        except OSError:
            return cur
    return cur


def revision_of(proj: dict) -> str:
    """sha256 over the authored build content; compile flags live in build records, not here. A
    target's group is only where the picker lists it, so it never makes a build stale."""
    core = {k: proj.get(k) for k in ("files", "targets", "dims", "defaults", "entries")}
    if isinstance(core["targets"], list):
        core["targets"] = [{k: v for k, v in t.items() if k != "group"} if isinstance(t, dict) else t
                           for t in core["targets"]]
    return hashlib.sha256(json.dumps(
        core, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode()).hexdigest()[:16]


def unknown_project(cfg: _OpConfig, pid: str):
    """``(404, unknown_project)`` when there is no project ``pid``, else None; creates nothing."""
    pdir = os.path.join(cfg.data_dir, "projects")   # not _projects_dir: it makes the directory
    path = _confined(pdir, pid) if os.path.isdir(pdir) else None
    if path is None or not os.path.isfile(path):
        return 404, {"ok": False, "stage": "request", "code": "unknown_project",
                     "error": f"no project {pid!r}"}
    return None


def _load_project2(cfg: _OpConfig, pid, *, migrate=True):
    """The stored project@2 document ``pid`` -> ``(proj, None)`` or ``(None, refusal)``. ``migrate`` False
    only reads it, for a caller that must write nothing (project2.one_target_artifact)."""
    if not isinstance(pid, str) or not _ID_RE.match(pid):
        return None, _req400("'id' must be a valid project id")
    missing = unknown_project(cfg, pid)
    if missing is not None:
        return None, missing
    path = _confined(_projects_dir(cfg), pid)
    try:
        proj = json.load(open(path))
    except (OSError, ValueError) as e:
        return None, (200, {"ok": False, "stage": "load", "error": f"project {pid!r} is unreadable: {e}"})
    if not isinstance(proj, dict) or proj.get("schema") != P2_SCHEMA:
        return None, _req400(f"project {pid!r} is not a {P2_SCHEMA} document "
                             "(project_build/entries/run need one)")
    return (migrate_build_seed(cfg, pid, proj, path) if migrate else proj), None


def _pindex_path(cfg: _OpConfig, pid: str) -> Optional[str]:
    """The project-index sidecar, confined under the projects dir like the documents themselves."""
    return _confined(_projects_dir(cfg), f"{pid}.index")


def _read_pindex(path: str) -> Optional[dict]:
    try:
        d = json.load(open(path))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("schema") == PINDEX_SCHEMA else None


def _load_pindex(cfg: _OpConfig, pid: str) -> dict:
    path = _pindex_path(cfg, pid)
    d = _read_pindex(path) if path is not None and not os.path.islink(path) else None
    return d or {"schema": PINDEX_SCHEMA, "project": pid, "targets": {}}


@contextlib.contextmanager
def _locked_pindex(cfg: _OpConfig, pid: str):
    """The project index under its lock -> ``(path, the current document or None)``."""
    path = _pindex_path(cfg, pid)
    if path is None or os.path.islink(path):
        raise OSError(f"refusing project-index path for {pid!r} (escapes "
                      "the projects directory or is a symlink)")
    with locked(path, mkdir=False):
        yield path, _read_pindex(path)


def _write_pindex(path: str, doc: dict) -> None:
    from . import project_owners
    with project_owners.writing(path, doc, index=True):
        with _atomic_output(path) as f:
            json.dump(doc, f, indent=1, sort_keys=True)


def _save_pindex(cfg: _OpConfig, pid: str, pindex: dict, targets: Optional[List[str]] = None) -> None:
    """Merge-save the project index under its own lock, overlaying only the target ids this caller owns.

    A target build must pass ``targets``: two targets build on two lanes, and republishing a whole
    snapshot put the other build's stale ``built_revision`` back. An owned id absent from
    ``pindex`` is dropped. ``targets=None`` (a seeder, a wholesale rewrite) republishes every target
    it carries but still merges in the file's others, since a second server may share the data dir.
    """
    mine = pindex.get("targets") or {}
    with _locked_pindex(cfg, pid) as (path, cur):
        merged = dict((cur or {}).get("targets") or {})
        out = dict(cur if cur is not None and targets is not None else pindex)
        for tid in (mine if targets is None else targets):
            if tid in mine:
                merged[tid] = mine[tid]
            else:
                merged.pop(tid, None)
        out.update(schema=PINDEX_SCHEMA, project=pid, targets=merged)
        if pindex.get("revision") is not None:
            out["revision"] = pindex["revision"]
        _write_pindex(path, out)


def _save_pindex_written(cfg: _OpConfig, pid: str, tid: str, shas: Dict[str, str],
                         doc_ns: int, actor: str, clear=()) -> None:
    """Record the bytes a write-back put in the document as ``tid``'s write-back base for the
    caller who posted them, merging into its ``written_sha256`` / ``written_ns`` /
    ``written_by`` sub-keys only (a scan or the other target's build owns the rest).
    ``doc_ns``: the ``updated_ns`` of the save that wrote them; ``actor``: who posted them (only
    their next post is judged against these bytes: another caller's edit over them conflicts).
    ``clear``: files this save wrote for a caller that sent its own base (the web pane), which
    keeps that base itself: their record goes, so no caller of the same principal inherits it.

    The document save and this record take two locks, so two servers' write-backs can record in
    the other order than they saved: a file keeps the record of the newer save. The record lives
    until the next build stamp or phase-A record of ``tid`` replaces the row: a refused build
    leaves it, so the next post is judged against what the document now holds.
    """
    with _locked_pindex(cfg, pid) as (path, cur):
        cur = cur or {"schema": PINDEX_SCHEMA, "project": pid, "targets": {}}
        targets = dict(cur.get("targets") or {})
        row = dict(targets.get(tid) or {})
        old_sha, old_ns, old_by = (row.get(k) for k in ("written_sha256", "written_ns", "written_by"))
        old_sha = dict(old_sha) if isinstance(old_sha, dict) else {}
        old_ns = dict(old_ns) if isinstance(old_ns, dict) else {}
        old_by = dict(old_by) if isinstance(old_by, dict) else {}
        for rel in clear:
            # a tombstone: the stamp stays, so an older save's record landing late cannot return
            if not (isinstance(old_ns.get(rel), int) and old_ns[rel] > doc_ns):
                old_sha.pop(rel, None)
                old_by.pop(rel, None)
                old_ns[rel] = int(doc_ns)
        for rel, sha in shas.items():
            prev_ns = old_ns.get(rel)
            if isinstance(prev_ns, int) and prev_ns > doc_ns:
                continue          # a newer save already recorded (or cleared) this file
            old_sha[rel], old_ns[rel], old_by[rel] = sha, int(doc_ns), str(actor)
        row["written_sha256"], row["written_ns"], row["written_by"] = old_sha, old_ns, old_by
        targets[tid] = row
        _write_pindex(path, dict(cur, targets=targets))


def _save_pindex_scan(cfg: _OpConfig, pid: str, tid: str, scan: dict) -> None:
    """Persist one target's cached entry scan, writing only its ``scan`` sub-key.

    Writing the whole target back would republish a stale ``built_revision`` over a concurrent
    build's; owning one field is what lets an entries scan and a build share a target.
    """
    with _locked_pindex(cfg, pid) as (path, cur):
        cur = cur or {"schema": PINDEX_SCHEMA, "project": pid, "targets": {}}
        targets = dict(cur.get("targets") or {})
        targets[tid] = dict(targets.get(tid) or {}, scan=scan)
        _write_pindex(path, dict(cur, targets=targets))


def _scan_key(proj: dict, target: dict, rels) -> Optional[str]:
    """The content key of one target's entry scan; None (never cache) when the closure is unknown.

    Not the project revision: one keystroke would invalidate every target (1175 ms for 7 targets
    against 198 ms for the edited one on dsv4-parts). It covers the target spec, the content of
    every file the parse read, the document's file-name set (a new file can satisfy an include),
    the clang args (the content-addressed shim path) and every file in the shim's search dirs.
    """
    if not isinstance(rels, list) or not rels:
        return None
    # An include-path env var redirects the search invisibly to this key, and this record outlives
    # the process: never cache while one is set.
    from .. import parse_inputs
    if parse_inputs.cache_bypassed():
        return None
    files = proj.get("files") or {}
    h = hashlib.sha256()
    h.update(json.dumps(target, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
    h.update(b"\0names\0")
    h.update(json.dumps(sorted(files), separators=(",", ":")).encode())
    try:
        from ..cuda_shim import clang_args
        from ..entries import search_dir_state
        args = list(clang_args())
        h.update(b"\0args\0")
        h.update(json.dumps(args, separators=(",", ":")).encode())
        names = search_dir_state(args)
    except Exception:
        return None           # cannot pin the parse arguments: do not cache
    if names is None:
        return None           # over the names budget: do not cache
    h.update(b"\0shimnames\0")
    h.update(json.dumps(names, separators=(",", ":")).encode())
    for rel in sorted(set(rels)):
        f = files.get(rel)
        if not isinstance(f, dict) or not isinstance(f.get("content"), str):
            return None       # the scan read something the document does not
        h.update(b"\0" + rel.encode() + b"\0")
        h.update(hashlib.sha256(f["content"].encode()).digest())
    return h.hexdigest()[:16]


_CANCELLED_KEEP = 8  # dropped-build breadcrumbs a pindex keeps


def prune_pindex(cfg: _OpConfig, pid: str, keep_ids) -> list:
    """Drop build records of targets the document no longer has -> ``[{target, artifact_name}]``.

    ``_save_pindex`` merges, so a removed target's record would claim its artifact forever
    (artifact_delete refuses it, the project pane no longer lists it). Records only, never files:
    the artifact becomes an ordinary deletable scratch row. A dropped record's parked phased build
    is cancelled here too, since its marker would gate the whole project with a 409.
    """
    path = _pindex_path(cfg, pid)
    if path is None or os.path.islink(path) or not os.path.exists(path):
        return []
    keep = set(keep_ids)
    dropped = []
    with _locked_pindex(cfg, pid) as (path, cur):
        if cur is None:
            return []
        targets = dict(cur.get("targets") or {})
        stranded = []
        for tid in sorted(set(targets) - keep):
            rec = targets.pop(tid) or {}
            dropped.append({"target": tid, "artifact_name": rec.get("artifact_name")})
            pend = rec.get("pending_build")
            if isinstance(pend, dict) and pend.get("token"):
                stranded.append((tid, pend["token"]))
        if not dropped:
            return []
        out = dict(cur, targets=targets)
        if stranded:
            # the marker the collect would find is about to go: leave a bounded breadcrumb so a
            # collecting client learns what became of its build
            prev = [r for r in (cur.get("cancelled_builds") or []) if isinstance(r, dict)]
            out["cancelled_builds"] = (
                [{"token": tok, "target": tid} for tid, tok in stranded] + prev)[:_CANCELLED_KEEP]
        _write_pindex(path, out)
    for tid, tok in stranded:
        # advisory: the document edit already landed, and raising would make it look like it did not
        with contextlib.suppress(Exception):
            cancel_parked_build(cfg, artifact_name(pid, tid), tok)
    return dropped


def cancel_parked_build(cfg: _OpConfig, name: str, token: str) -> None:
    """Close a parked phased build, clear its pending gate and drop its fast view. A Run's GPU boot the
    build carries past its reply stops, since that Run never comes (serve/run_preboot.py)."""
    from . import run_preboot
    run_preboot.release(token)
    _phased.close_entry(_phased.take(token))
    _phased.clear_pending(cfg.workdir, name)
    os.unlink(os.path.join(cfg.data_dir, _phased.fast_artifact_file(name)))


def artifact_reply_keys(name: str) -> dict:
    """The artifact name the other tools take, said in a line: agents copied the hashed name around."""
    return {"artifact_name": name,
            "artifact_note": f'the other tools (run, profile, ref_set, '
                             f'launch_spec, ...) take name: "{name}"'}


def artifact_project_of(cfg, name: str):
    """``(pid, tid)`` of the project target whose build is artifact ``name``, or None.

    A name match is not provenance: the name survives a pruned target, and re-adding a target with
    the same id rebuilds it (plan inheritance then applied the new plan to the old cubin), so the
    build index must also record this artifact as that target's build.
    """
    from . import project_owners
    return project_owners.owner(cfg.data_dir, name, built=True)


def _target_of(proj: dict, tid) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    targets = proj.get("targets") or []
    if tid is None:
        if len(targets) == 1:
            return targets[0], None
        return None, _req400(
            f"this project has several targets — pass 'target' (one of {[t['id'] for t in targets]})")
    for t in targets:
        if t.get("id") == tid:
            return t, None
    return None, _req400(f"unknown target {tid!r} " f"(targets: {[t['id'] for t in targets]})")


def target_include_dirs(target: dict) -> List[str]:
    """A target's -I dirs, tree-relative and in order, as its build takes them (the root when it
    names none): the advisor compile, the entry scan and the trace search exactly these, and each
    include guard resolves through them."""
    return list(target.get("include_dirs") or ["."])


def _ast_entries_for_tree(tree: str, target: dict, posted: Optional[Dict[str, str]] = None,
                          memo_only: bool = False) -> Optional[Tuple[list, list, list]]:
    """Source-level ``__global__`` entries of a materialized target tree -> ``(entries, notes, dep_rels)``.

    ``dep_rels`` is the tree-relative closure the parse read (main first), or None when unknown:
    then the caller must not cache. ``posted``: ``{relpath: sha256}`` of the bytes the build just
    wrote into ``tree`` (entries.list_global_entries ``vouched``). ``memo_only``: None unless the
    AST memo holds the listing.
    """
    from ..entries import list_global_entries, vouch
    main_rel = target["main"]
    main_path = os.path.join(tree, *main_rel.split("/"))
    # the build's own search (verify.search_dirs): a root ahead of its dirs parsed another unit
    incs = [tree if d == "." else os.path.join(tree, d) for d in target_include_dirs(target)]
    vouched = (vouch({os.path.join(tree, *rel.split("/")): sha for rel, sha in posted.items()})
               if posted else None)
    try:
        res = list_global_entries(main_path, includes=incs, project_root=tree, vouched=vouched,
                                  memo_only=memo_only)
    except Exception as e:
        if memo_only:
            return None
        return [], [f"entry enumeration failed: {type(e).__name__}: {e}"], None
    if res is None:
        return None
    deps = res.get("deps")
    rels: Optional[List[str]] = None
    if isinstance(deps, list):
        root = os.path.realpath(tree)
        rels = [main_rel]
        for p in deps:
            rp = os.path.realpath(p)
            # Outside the tree are the shim's own headers, covered by the clang args in _scan_key;
            # voiding the closure for them would make every real project uncacheable.
            if rp == root or not rp.startswith(root + os.sep):
                continue
            rels.append(os.path.relpath(rp, root).replace(os.sep, "/"))
    return res["entries"], res["notes"], rels


def _merge_catalog(tid: str, ast_entries: list, catalog: list) -> List[dict]:
    """The built cubin's symbols joined with the source AST; source-only rows stay provisional."""
    rows: List[dict] = []
    matched_ast = set()

    def ast_match(qname: str, nparams):
        cands = [i for i, e in enumerate(ast_entries)
                 if (e["qualified_name"] == qname or e["name"] == qname)
                 and (nparams is None or len(e["params"]) == nparams)]
        if len(cands) != 1:
            cands = [i for i, e in enumerate(ast_entries)
                     if e["qualified_name"] == qname or e["name"] == qname]
        return cands[0] if len(cands) == 1 else None

    for c in catalog:
        nparams = len(c["params"]) if c["params"] is not None else None
        ai = ast_match(c["qualified_name"], nparams)
        row = {"fid": f"{tid}::{c['symbol']}", "target": tid,
               "symbol": c["symbol"], "demangled": c["demangled"],
               "qualified_name": c["qualified_name"],
               "template_args": c.get("template_args"),
               "params": c["params"], "provisional": False}
        if ai is not None:
            matched_ast.add(ai)
            e = ast_entries[ai]
            row.update({"file": e["file"], "line": e["line"],
                        "param_names": [p["name"] for p in e["params"]]})
            if c["params"] is None:        # extern "C": types from the AST
                row["params"] = [p["canonical"] or p["type"] for p in e["params"]]
        rows.append(row)
    for i, e in enumerate(ast_entries):
        if i in matched_ast:
            continue
        rows.append({"fid": f"{tid}::{e['qualified_name']}",
                     "target": tid, "symbol": None, "demangled": None,
                     "qualified_name": e["qualified_name"],
                     "template_args": None,
                     "params": [p["type"] for p in e["params"]],
                     "param_names": [p["name"] for p in e["params"]],
                     "file": e["file"], "line": e["line"],
                     "provisional": True,
                     "is_template": e["is_template"]})
    return rows


def _materialize_doc_tree(dest: str, proj: dict, target: dict):
    """Rewrite ``dest`` with the document's files -> ``(main_path, dest, None)`` or ``(None, None, refusal)``.

    For side compiles beside a built artifact, never the live ``tree/``; a symlinked path
    component still refuses.
    """
    # Screen posted includes here too: a project document reaches this side compile (the compile
    # advisor) without going through the recompile staging guard, so an escaping #include in a
    # stored document would otherwise reach nvcc.
    from .. import include_guard
    why = include_guard.refusal({rel: f["content"] for rel, f in proj["files"].items()
                                 if isinstance(f, dict) and isinstance(f.get("content"), str)},
                                target_include_dirs(target))
    if why is not None:
        return None, None, (400, why)
    for child in os.listdir(dest):
        p = os.path.join(dest, child)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                os.unlink(p)
    for rel, f in proj["files"].items():
        comps = rel.split("/")
        d = _safe_dir_chain(dest, comps[:-1])
        if d is None:
            return None, None, (400, {
                "ok": False, "stage": "request",
                "error": f"bad file path {rel!r}: a symlinked directory component would redirect the write"})
        fd = os.open(os.path.join(d, comps[-1]),
                     os.O_WRONLY | os.O_CREAT | os.O_TRUNC
                     | getattr(os, "O_NOFOLLOW", 0), 0o644)
        with os.fdopen(fd, "w") as fh:
            fh.write(f["content"])
    return os.path.join(dest, *target["main"].split("/")), dest, None


def _materialize_scan(cfg: _OpConfig, name: str, proj: dict, target: dict):
    # the scan dir, never tree/: a stale revision must not land beside the built cubin
    scan, err = _artifact_subdir(cfg.workdir, name, "scan")
    if err is not None:
        return None, None, (200, {"ok": False, "stage": "persist", "error": err})
    return _materialize_doc_tree(scan, proj, target)
