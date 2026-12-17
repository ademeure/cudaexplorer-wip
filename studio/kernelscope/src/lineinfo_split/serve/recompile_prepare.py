"""Prepare a build: validate the /api/recompile request, put its source on disk and key the memo.

`prepare_build` decides what to build identically for the one-shot build and phase A, in phases:
admit the name, resolve defines, stage the source (a posted tree, or one file), read the build
options, run the inline-SASS pre-pass, then key the memo on exactly the bytes that will compile.
Each phase fills ``prep``, the dict every later phase reads:

- the source: ``name``, ``arch``, ``src_path`` (the main file the build compiles),
  ``build_workdir``, ``project_root``, ``tree_form``, ``relpaths`` and ``main_rel`` (files form),
  ``extra`` (the files form's ``{files, main}`` reply keys), ``include_dirs`` (the request's relative
  -I dirs, keyed) and ``includes_abs`` (resolved), ``source_sha256`` (the posted single-file text
  before any rewrite), ``unroll1``, ``inline_sass``;
- the options: ``nvcc_flags``/``nvcc_from`` (request | launch_spec | default),
  ``defines``/``defines_from`` (request | launch_spec | plan | default), ``define_sources`` (each
  name's layer, when a plan or a #plan block gave one: docs/PLAN_DEFINES.md), ``infile_plans``
  (``{kernel name as written: its in-file #plan layer}``, read from the posted text before anything else,
  serve/plan_infile_layer.py), ``scan_nvcc_flags``, ``verify_mode`` (full | manual | off),
  ``inline_artifact``, and ``build_kw``, the keywords both phases build with;
- the memo: ``memo_key`` (None while a deferred dependency scan runs), ``memo_ok``,
  ``memo_skip_why``, ``memo_material`` (the key's material, frozen before the compile; its deps at the scan's end),
  ``sources_fp``, ``deps_async`` (finished by `finalize_memo`), and the include closure the persist
  re-proves: ``deps``, ``deps_hint`` (phase A reuses the scan), ``deps_shadow``, ``deps_reused``,
  ``deps_root``.

The op and the phases after it add ``memo_state`` (hit | miss | off), ``prepare_ms``,
``supersede_seq``, ``early_run``, ``body_only_blocked_why`` and the private ``_publish``,
``_upgrade_token``, ``_parts_art``, ``_partial_art``, ``_proof_ok``, ``_verdict_unrecorded``,
``_inline_store_sha256`` and ``_source_refusal`` (serve/tree_record.py:record_source).
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import time
from typing import Optional, Tuple

from rsi_core import forksafe

from .. import library_sources, nvrtc_path, posted_tree, stages, versions
from ..pipeline_rows import LibraryPolicy
from ..names import artifact_name
from ..nofollow import dir_syncs
from ..clang_setup import defines_to_flags, validate_defines
from ..plan_defines import PLAN_SOURCES
from ..launch.records import new_kernel_scratch_error
from ..names import RESERVED_NAME_CODE, RESERVED_NAME_HINT, reserved_name_error
from ..toolbox import REPO_HEADER_DIRS
from ..unroll import DirectiveError
from . import (agent_copy, artifact_slice, buildmemo, inline_sass_build, launch_spec, op_stop,
               plan_build_defines, plan_infile_layer, source_stamps, tree_record)
from .demo_state import source_sha256
from .import_ops import imported_refusal, index_row
from .nvcc_policy import validate_flags
from .op_schema_keys import VERIFY_MODES
from . import tool_roots  # noqa: F401  (it names a release's own host compiler to library_sources)
from .unroll_view import HiddenDirective, apply_unroll1, apply_unroll1_files, unroll_mode
from .validate import (_MAX_FILES, _OpConfig, _artifact_dir, _atomic_output, _materialize_files,
                       _req_name, _validated_arch, absent_arch_refusal, artifact_arch, release_refusal)

Reply = Tuple[int, dict]


def _bad(error: str) -> Reply:
    return 400, {"ok": False, "stage": "request", "error": error}


def prepare_build(cfg: _OpConfig, body: dict, before_write=None,
                  frozen_replay: bool = False) -> Tuple[Optional[dict], Optional[Reply]]:
    """Validate the request and put the source on disk -> ``(prep, None)`` or ``(None, refusal)``.

    ``before_write`` runs once, just before the first filesystem write, so a malformed POST never
    cancels a good outstanding build. A frozen replay republishes an artifact as it is: no unroll
    transform.
    """
    # Two spans because they fail for different reasons; unnamed, this prefix was the largest
    # unexplained cost on a memo hit.
    t_guard = time.monotonic()
    t_request_wall = time.time()     # the deferred dependency scan compares file times against it
    name, arch, err = _admit(cfg, body)
    if err is not None:
        return None, err
    stages.span_since("guard", t_guard)
    gate = _WriteGate(before_write)
    # The unroll option transforms the source before anything hashes or writes it, so the memo key,
    # the on-disk .cu and both phases see one compile text.
    with stages.part("prepare:unroll"):
        unroll = None if frozen_replay else unroll_mode(cfg, name)
    prep = {"name": name, "arch": arch, "inline_artifact": body.get("inline_artifact") is True,
            # a frozen replay writes the saved text as it is: no kernelscope: comment is read
            "unroll_from_source": not frozen_replay,
            # the reply's artifact_slice in place of the artifact (a memo hit, a plain build); an
            # upgrade's own body decides again
            "inline_slice": artifact_slice.slice_spec(body.get("inline_slice"))[0],
            "t_request_wall": t_request_wall,
            # the files this build writes, as it wrote them (serve/source_stamps.py)
            "source_stamps": {}}
    source_stamps.begin(prep["source_stamps"])
    with stages.part("prepare:stored_build"):
        record, record_error = _stored_build(cfg, name, "build")
    if record_error is not None:
        return None, record_error
    prep["settings_record"] = dict(record or {})
    if isinstance(body.get("_ref_origin"), dict):
        prep["ref_origin"] = dict(body["_ref_origin"])
    proj = body.get("_project")
    if isinstance(proj, dict) and name == artifact_name(str(proj.get("project")), str(proj.get("target"))):
        # only that target's own build may name it: a request's _project for another name is ignored
        prep["project_of"] = dict(proj)
    # The page's rebuild after a lost upgrade posts the text phase A built, and the reset's undo
    # puts back the previous state: neither writes over a file saved since, checked now, before
    # the gate stops anything, and again with the write.
    err = _saved_since(cfg, name, body, lock=True)
    if err is not None:
        return None, err
    stage = _stage_tree if body.get("files") is not None else _stage_single_file
    # The source, its marked twin and the staged inline-SASS store are renamed into the kernel's
    # work directory, whose entries sync once, at the end (nofollow.dir_syncs).
    with dir_syncs():
        # the first refusal wins, and nothing is written before the gate opens. A tree's staging
        # opens the gate itself, so its prepare:stage runs on through its write (materialize) and
        # its prepare:options comes after the prepare span: both rows can exceed that span
        err = (_read_infile_plans(prep, body)
               or _part("prepare:defines", _resolve_defines, cfg, prep, body)
               or _part("prepare:stage", stage, cfg, prep, body, unroll, gate)
               or _part("prepare:options", _build_options, cfg, prep, body) or gate.open())
        if err is not None:
            _save_posted(cfg, prep)
            return None, err
        if prep["pending_source"] is not None:
            err = _write_single_source(cfg, prep, body)
            if err is not None:
                return None, err
        err = _prepass(cfg, prep, body)
    _save_posted(cfg, prep)
    if err is not None:
        return None, err
    del prep["pending_source"]
    _key_memo(cfg, prep, t_request_wall)
    prep["build_kw"].update(arch=arch, workdir=prep["build_workdir"], tree_form=prep["tree_form"],
                            project_root=prep["project_root"], includes=prep["includes_abs"] or None,
                            embed_roots=_embed_roots(cfg, prep),
                            library_policy=LibraryPolicy(_source_deps(prep), prep["library_depth"]))
    return prep, None


def file_identity(path: str, ours: Optional[os.stat_result] = None) -> Optional[tuple]:
    """Which file ``path`` is now (device, inode, mtime, size), or None: a write by rename makes a new one, and a
    write in place changes its time. With ``ours`` (an fstat of the file a write just published there), None
    unless ``path`` is still that file, unwritten since."""
    try:
        st = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    # no ctime, unlike statkey.from_stat: ``ours`` is taken before the rename that publishes the file,
    # and that rename moves its ctime
    now = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    if ours is not None and now != (ours.st_dev, ours.st_ino, ours.st_mtime_ns, ours.st_size):
        return None
    return now


def _saved_work_moved(cfg: _OpConfig, prep: dict, body: dict) -> bool:
    """Whether the saved work that the sweep editor's in-file save (serve/sweep_plan_edit.py) edited moved while
    this build waited for its gate, so the build must not write: the .cu is no longer the text the save read, a
    source tree or an inline-SASS twin was saved beside it, or a forced unroll set since would rewrite the edited
    text. recompile's retry after a stop for room (``_stopped_for_room``) whose first attempt wrote finds that very
    file (``_saved_write``), and nothing else: a file holding the same text, such as the person's save of the
    original text back, is a save made since."""
    sink = body.get("_saved_write")
    if body.get("_stopped_for_room") and isinstance(sink, dict) and "file" in sink:
        disk_moved = sink["file"] is None or file_identity(prep["src_path"]) != sink["file"]
    else:
        try:
            saved = tree_record.file_sha(prep["src_path"])
        except OSError:
            saved = None
        disk_moved = saved != body["_expect_saved_sha256"]
    return (disk_moved
            or prep["pending_source"] != body.get("source")
            or posted_tree.saved(cfg.workdir, prep["name"]) is not None
            or os.path.lexists(prep["src_path"] + ".orig"))


def _saved_since(cfg: _OpConfig, name: str, body: dict, lock: bool = False) -> Optional[Reply]:
    """The refusal of a build that may write only over files nobody saved since it was asked
    for, when one was saved or nothing proves it was not; None otherwise and for any other
    build. Those builds are the page's rebuild after its upgrade was lost (``_fallback_of``,
    source_stamps.fallback_refusal) and a build inside source_stamps.unless_saved (the tutorial
    reset's undo). ``lock`` takes the source lock, which the write's own check already holds."""
    token = body.get("_fallback_of")
    with (source_stamps.lock(cfg, name) if lock else contextlib.nullcontext()):
        return (source_stamps.guard_refusal(name)
                or (source_stamps.fallback_refusal(cfg, name, token) if token is not None else None))


def _write_single_source(cfg: _OpConfig, prep: dict, body: dict) -> Optional[Reply]:
    """Write the one source, and stamp it, under the kernel's source lock, so a save cannot land
    between a settings-only rebuild's, a fallback's or a sweep save's last check and the write
    (serve/source_stamps.py)."""
    name, data = prep["name"], prep["pending_source"].encode("utf-8")
    with source_stamps.lock(cfg, name):
        err = _saved_since(cfg, name, body)
        if err is not None:
            return err
        if body.get("_expect_saved_sha256") is not None and _saved_work_moved(cfg, prep, body):
            from .validate import refuse
            return refuse(409, "request", "saved_source_moved",
                          f"{name!r}'s saved source changed while this build waited, so the edit made "
                          "from it was not built. Nothing was written.")
        if body.get("_settings_only"):
            # again after the gate: its wait for a background build (_take_the_tree) can be long,
            # and a watched edit does not take the build lock
            why = _saved_source_changed(cfg, name, os.path.dirname(prep["src_path"]),
                                        body["source"], prep["pending_source"])
            if why is not None:
                return _unbuilt_work(name, why)
        posted_tree.forget(cfg.workdir, name)       # the saved text is this one source now
        sink = body.get("_saved_write")             # the sweep editor's (serve/sweep_plan_edit.py)
        with stages.span("materialize"), _atomic_output(prep["src_path"], "wb") as f:
            f.write(data)
            if isinstance(sink, dict):
                f.flush()
                ours = os.fstat(f.fileno())
        source_stamps.record(prep.setdefault("source_stamps", {}), prep["src_path"], data)
        if isinstance(sink, dict):
            # its put-back after a failed build is of the very file this build wrote, and of nothing
            # that took its place before this note
            sink["file"] = file_identity(prep["src_path"], ours)
        # the pre-pass writes a .orig twin only for a marked source, so one an earlier build
        # left would pass for this source's in its record and the ktime probe; a
        # tree is cleared before it is written
        try:
            os.unlink(prep["src_path"] + ".orig")
        except FileNotFoundError:
            pass
        except OSError as e:
            return (200, {"ok": False, "stage": "inline-sass", "name": name,
                          "error": f"cannot remove the marked twin an earlier build left: {e}"})
    return None


def _part(name: str, step, *args):
    """``step(*args)``, timed as the rollup row ``name``."""
    with stages.part(name):
        return step(*args)


def _source_deps(prep: dict):
    """The real paths this build's dependency scan read, for the artifact's library sources
    (pipeline_rows._collect_library_files). It is the scan the memo key already runs beside the
    build (``deps_async``, else ``deps_hint``, else the rows of a recorded scan proved again),
    waited for and never run again: a second ``nvcc -M`` here cost each recompile about 0.24 s in
    each of its two artifact steps. Only a build that has no such scan runs one. None when
    it cannot say."""
    src, arch, root = prep["src_path"], prep["arch"], prep["project_root"]
    flags, includes = prep.get("scan_nvcc_flags", prep.get("nvcc_flags")), prep["includes_abs"] or None
    holder = prep.get("deps_async")           # read now: the op takes it out of ``prep`` as it ends

    def read():
        from .. import nvtools
        try:
            hint = prep.get("deps_hint")
            if holder is not None:
                # a scan that a write raced keeps its hint and has no rows: it may predate the
                # bytes the compile read, so it is not this build's list
                scan = holder.result()
                hint = scan.hint if scan.rows is not None else None
            deps = raw_dep_paths(hint)
            if deps is None and prep.get("deps_reused"):
                # a recorded scan proved again for known sources has rows and no path list
                deps = buildmemo._row_paths(prep["deps"], prep["deps_root"])
            if deps is None:
                deps = nvtools.scan_dependencies(src, arch=arch, opt="-O3", extra=buildmemo._scan_extra(
                    flags, "-O3", includes, src, root))
        except Exception:
            return None
        return {os.path.realpath(d) for d in deps} if deps else None
    return read


def _embed_roots(cfg: _OpConfig, prep: dict) -> list:
    """The only files a ``#line`` can make this build's artifact embed, size or hash
    (pipeline_rows._collect_library_files): the directories of headers a compile reads
    (library_sources.header_dirs, the same list that labels a library header, and our shipped probe
    headers) and the kernel's own directory, whether or not this serve sandboxes its tools. Not the
    rest of what a tool may read (toolbox.base_read_roots): /usr/lib, /usr/bin and /etc/ld.so.cache
    hold no header, and a ``#line`` naming a file there got its text back in the artifact. A
    files-form tree and a single-file source both live under the kernel's directory, while a
    single-file ``project_root`` may name the whole workdir, which would let one kernel embed
    another's files, so it is not a root. They are host paths, so they stay out of the build record
    (recompile_persist.freshness_fields)."""
    return [*library_sources.header_dirs(), *REPO_HEADER_DIRS, os.path.join(cfg.workdir, prep["name"])]


class _WriteGate:
    """Closes the ``prepare`` span and runs ``before_write`` once, just before the first write.

    The span closes at most once, so the op bar's segments tile whichever branch writes first.
    """

    def __init__(self, before_write):
        self._before_write = before_write
        self._t_prepare: Optional[float] = time.monotonic()

    def open(self) -> Optional[Reply]:
        if self._t_prepare is not None:
            stages.span_since("prepare", self._t_prepare)
            self._t_prepare = None
        hook, self._before_write = self._before_write, None
        return hook() if hook is not None else None


def _build_arch(cfg: _OpConfig, name: str, body: dict):
    """The arch a build of ``name`` compiles for -> ``(arch, None)`` or ``(None, refusal)``.

    A rebuild naming neither arch nor gpu_type keeps the artifact's arch, never the serve's saved default GPU, which
    another client may have picked. A starting kernel with an arch of its own keeps that one even where no GPU of the
    server loads it, because its source compiles for no other; its run then meets the plan's GPU lock. The reference
    twin's first build has no build of its own yet, so its kernel's build says whether it is the release's."""
    from ..names import is_twin, kernel_of
    from ..occupancy import canon_arch
    from ..starting_kernels import own_arch
    built = None
    if body.get("gpu_type") is None:
        built = artifact_arch(cfg.data_dir, name) or (
            artifact_arch(cfg.data_dir, kernel_of(name)) if is_twin(name) else None)
    own = own_arch(name, built)
    asked = body.get("arch")
    if own and (asked is None or canon_arch(asked) == canon_arch(own)):
        absent = absent_arch_refusal(own)
        return (None, absent) if absent else (own, None)
    return _validated_arch(body, cfg, own_arch=built if body.get("arch") is None else None)


def _admit(cfg: _OpConfig, body: dict):
    """The name and arch this request may build -> ``(name, arch, None)`` or ``(None, None, refusal)``."""
    name, err = _req_name(body)
    if err is not None:
        return None, None, err
    with stages.part("guard:arch"):
        arch, err = _build_arch(cfg, name, body)
    if err is not None:
        return None, None, err
    with stages.part("guard:name"):
        err = artifact_name_guard(cfg.data_dir, name, rebuild_existing=body.get("_rebuild_existing") is True)
    if err is not None:
        return None, None, err
    # a copy-shaped name is an agent's copy only by the serve's marker: a new target may not take one
    with stages.part("guard:copy"):
        why = agent_copy.new_name_refusal(cfg.workdir, cfg.data_dir, name)
    if why is not None:
        return None, None, (400, {"ok": False, "stage": "request", "code": "reserved_name", "error": why})
    # the release its build record names: one this server lacks, or that cannot build the arch, is
    # refused by name before anything is written (validate.release_refusal)
    choice, release = nvrtc_path.recorded_build(os.path.join(cfg.workdir, name))
    err = release_refusal(release, choice, arch)
    if err is not None:
        return None, None, err
    return name, arch, None


def reserved_refusal(name: str, data_dir: Optional[str] = None) -> Optional[Reply]:
    """The 400 ``reserved_name`` for a name the data dir keeps (names.RESERVED_NAMES) or one whose
    artifact would end ``index.json`` like a catalog, and, given ``data_dir``, for a build's scratch
    name (names.BUILD_SCRATCH_NAMES) that no kernel there holds yet, so a build never makes a new
    kernel of that name while one that has it keeps building; else None. A build checks it
    before it takes a lock or stamps anything, so a refused name leaves no byte behind."""
    fname = f"{name}.json"
    if fname.lower().endswith("index.json"):     # index/tindex/mindex/gindex/...
        return (400, {"ok": False, "stage": "request", "code": RESERVED_NAME_CODE,
                      "error": f"name {name!r} is reserved: its artifact file {fname!r} collides "
                               "with a catalog index (*index.json)",
                      "hint": RESERVED_NAME_HINT})
    why = reserved_name_error(name)
    if why is None and data_dir is not None:
        why = new_kernel_scratch_error(data_dir, name)
    if why is not None:
        return (400, {"ok": False, "stage": "request", "code": RESERVED_NAME_CODE, "error": why,
                      "hint": RESERVED_NAME_HINT})
    return None


def artifact_name_guard(data_dir: str, name: str, *, rebuild_existing=False) -> Optional[Reply]:
    """A 400 for a name that would clobber something on disk, else None.

    ``*index.json`` names collide with the catalogs; an existing non-live artifact belongs to the
    batch pipeline (the UI forks those to ``<kernel>_live``); an imported binary has no source.
    """
    fname = f"{name}.json"
    row = index_row(data_dir, name)
    if isinstance(row, dict) and row.get("origin") == "import":
        return imported_refusal(
            name, row, "a recompile", http=400,
            hint="rebuild the kernel in its DSL and the capture re-imports "
                 "it, or POST this source under another name")
    refused = reserved_refusal(name, data_dir)
    if refused is not None:
        return refused
    # only the catalog's `live` mark says a live recompile made the file
    if versions.artifact_claimed(data_dir, name) and not (row or {}).get("live") and not rebuild_existing:
        return (400, {"ok": False, "stage": "request", "code": "batch_artifact",
                      "error": f"artifact {fname!r} already exists and was not created by a live "
                               "recompile (batch-pipeline or unknown provenance) — overwriting it "
                               f"would clobber it; POST under a distinct name (e.g. {name}_live)",
                      "hint": f"build it as {name + '_live'!r} (the web UI's live twin "
                              "of a batch kernel), then use that name",
                      "detail": {"build_as": name + "_live"}})
    return None


def _stored_build(cfg: _OpConfig, name: str, override_key: str):
    """The launch & build record's build view; a corrupt record refuses rather than building with
    the defaults."""
    try:
        return launch_spec.build_view(launch_spec.load_store(cfg.workdir, name)), None
    except ValueError as e:
        return None, (500, {"ok": False, "stage": "launch-spec-store",
                            "error": f"{e} — delete the file, POST /api/launch_spec {{'clear': true}}, or "
                                     f"send '{override_key}' explicitly to bypass it"})


def _read_infile_plans(prep: dict, body: dict) -> Optional[Reply]:
    """The posted files' ``#plan`` blocks, before the defines, which read their ``[defines]``, and before
    any write: a block that does not parse refuses at the person's line (docs/PLAN_DEFINES.md §3). A
    comment that only looks like a block is kept as a warning for the reply, and so are each kernel's use of the
    blocks above its own and a ``__cluster_dims__`` with doubled brackets (plan_infile_layer.build_notes)."""
    scan, refusal = plan_infile_layer.scan_texts(plan_infile_layer.posted_texts(body, prep["name"]))
    if refusal is not None:
        return refusal
    prep["infile_plans"] = scan.blocks
    if scan.warnings:
        prep["infile_plan_warnings"] = scan.warnings
    # each kernel that takes keys from a block above its own, or leaves some of theirs out, said in the reply
    inherited, more = plan_infile_layer.inherited_note(scan.blocks)
    if inherited:
        prep["infile_plan_inherited"] = inherited
    if more:
        prep["infile_plan_inherited_more"] = more
    # the same files' __cluster_dims__((x, y, z)), which compiles as another cluster than it reads
    doubled = plan_infile_layer.cluster_dims_warnings(body, prep["name"])
    if doubled:
        prep["cluster_dims_warnings"] = doubled
    return None


def _resolve_defines(cfg: _OpConfig, prep: dict, body: dict) -> Optional[Reply]:
    """The request's defines, else the launch & build record's, with the kernels' plan defines under
    them name by name (serve/plan_build_defines.py, docs/PLAN_DEFINES.md §7.3).

    Resolved before the unroll transform, so its parse sees the branch nvcc compiles.
    validate_defines is the security boundary; defines stay off nvcc_flags, whose safe policy
    refuses a raw -D.
    """
    record_tokens = None
    if body.get("defines") is None:
        record, err = _stored_build(cfg, prep["name"], "defines")
        if err is not None:
            return err
        record_tokens = launch_spec.resolved_defines(record)
    # a checkout's put-back compiles exactly the state's recorded set (checkout_ops._frozen_body)
    frozen = body.get("_frozen_defines") is True
    # a SASS define is never nvcc's, so no C++ of the posted source may read it (docs/PLAN_DEFINES.md
    # §2); a put-back of a frozen state reads no plan, so today's plans cannot refuse it
    resolved, _unread, refusal = plan_build_defines.resolve_defines(
        cfg, prep["name"], body.get("defines"), record_tokens, project_of=prep.get("project_of"),
        plans=not frozen, infile=prep["infile_plans"], texts=_posted_texts(body))
    if refusal is not None:
        return refusal
    prep.update(defines=resolved.tokens, defines_from=resolved.defines_from)
    if set(resolved.sources.values()) & set(PLAN_SOURCES):
        prep["define_sources"] = dict(resolved.sources)
    return None


def _posted_texts(body: dict) -> dict:
    """``{path: text}`` of the source a recompile request posts (a files tree, or one source), else {}."""
    files = body.get("files")
    if isinstance(files, dict):
        return {p: t for p, t in files.items() if isinstance(p, str) and isinstance(t, str)}
    return {"the source": body["source"]} if isinstance(body.get("source"), str) else {}


def _save_posted(cfg: _OpConfig, prep: dict) -> None:
    """Record the tree this attempt wrote as the kernel's saved text, with the work tree's digest
    as it left it (its pre-pass included), whether it fails or not: a later change on disk is
    someone's edit (lineinfo_split/posted_tree.py, serve/rebuild_ops._saved_tree)."""
    if prep.get("posted_tree") is None:
        return                          # no tree written (_stage_tree sets it once one is)
    try:
        posted_tree.save(cfg.workdir, prep["name"], prep["posted_tree"],
                         written=source_stamps.written_digest(cfg, prep))
    except OSError:
        posted_tree.forget(cfg.workdir, prep["name"])   # no saved text rather than an older one


def _stage_tree(cfg: _OpConfig, prep: dict, body: dict, unroll, gate: _WriteGate) -> Optional[Reply]:
    """The ``files`` form: materialize the posted tree under ``<workdir>/<name>``."""
    name, unroll1 = prep["name"], None
    files, main = body.get("files"), body.get("main")
    if isinstance(files, dict) and files and main is not None and (not isinstance(main, str) or main not in files):
        # _materialize_files refuses this too, in the same words, but only behind the gate below, which has by
        # then stopped a parked build of this kernel and claimed the kernel's name for a build that never starts
        return _bad(f"'main' {main!r} is not one of the posted files")
    if main is None and isinstance(files, dict):
        # the sole .cu, as _materialize_files infers it (it refuses any other tree)
        cus = [r for r in files if isinstance(r, str) and r.lower().endswith(".cu")]
        main = cus[0] if len(cus) == 1 else None
    posted = None
    if isinstance(files, dict) and len(files) > _MAX_FILES:
        # _materialize_files refuses this too, but only after the include guard below has built every
        # directory above every posted path, so the count is checked before that work
        return _bad(f"'files' has {len(files)} entries; the cap is {_MAX_FILES}")
    if isinstance(files, dict) and isinstance(main, str) and isinstance(files.get(main), str):
        # the tree as sent, before any transform: the version's tree and the saved text
        # (lineinfo_split/posted_tree.py)
        dirs = body.get("include_dirs")
        posted = posted_tree.parse(posted_tree.canonical(
            files, main, dirs if isinstance(dirs, list) else None))
        # The include guard first: the unroll parse below opens every file the posted tree
        # includes, in this process, outside the tool sandbox, so an absolute or escaping include
        # must be refused before it (a FIFO there hung the request; _materialize_files runs the
        # guard again, from its memo, before it writes).
        from .. import include_guard
        why = include_guard.refusal(files, [d for d in dirs if isinstance(d, str)]
                                    if isinstance(dirs, list) else [])
        if why is not None:
            return 400, why
        # one parse of the whole unit finds the device loops of every posted file (a malformed include_dirs
        # is refused just below; the parse gets only what is a list of names, so it never raises on one)
        try:
            transformed, unroll1 = apply_unroll1_files(
                files, main, name, prep["arch"], unroll, defines=prep["defines"],
                include_dirs=[d for d in dirs if isinstance(d, str)] if isinstance(dirs, list) else None,
                read_source=prep["unroll_from_source"])
        except DirectiveError as e:
            # a retired marker that hid an include is the include guard's refusal, a 400 like its others
            return (400 if isinstance(e, HiddenDirective) else 200), e.refusal()
        if unroll1 is not None:
            body["files"] = transformed
    # include_dirs are checked before the tree is written too, so a refused one leaves it alone
    _dirs, _abs, err = checked_include_dirs(body.get("include_dirs"),
                                            os.path.realpath(os.path.join(cfg.workdir, name, "tree")))
    if err is not None:
        return err
    if body.get("_settings_only"):
        why = _saved_tree_changed(cfg, name, posted, body["_settings_only"])
        if why is not None:
            return _unbuilt_work(name, why)
    # the last moment to stop a background phase B owning the tree before it is rewritten
    hold = gate.open()
    if hold is not None:
        return hold
    # the last check and the write, under the source lock, so no save lands between them
    with source_stamps.lock(cfg, name):
        err = _saved_since(cfg, name, body)
        if err is not None:
            return err
        if body.get("_settings_only"):          # again after the gate's wait, as for one source
            why = _saved_tree_changed(cfg, name, posted, body["_settings_only"])
            if why is not None:
                return _unbuilt_work(name, why)
        with stages.span("materialize"):
            src_path, project_root, relpaths, main_rel, err = _materialize_files(cfg, name, body)
        if err is not None:
            return err                  # refused before it wrote: the saved text stays
        for rel in relpaths:
            source_stamps.record(prep.setdefault("source_stamps", {}),
                                 os.path.join(project_root, *rel.split("/")))
    # the tree is written: it is the saved text, with what the attempt leaves, whatever comes next
    prep.update(posted_tree=posted, project_root=project_root)
    stages.note(files=len(relpaths or []))
    # a main in a subdirectory needs these -I dirs for root-relative quoted includes
    include_dirs, includes_abs, err = checked_include_dirs(body.get("include_dirs"), project_root)
    if err is not None:
        return err
    prep.update(src_path=src_path, project_root=project_root,
                build_workdir=os.path.join(cfg.workdir, name),   # per-name isolation
                extra={"files": relpaths, "main": main_rel}, tree_form=True,
                relpaths=relpaths, main_rel=main_rel, include_dirs=include_dirs,
                includes_abs=includes_abs, pending_source=None, source_sha256=None, unroll1=unroll1)
    return None


# A settings-only rebuild (propose_version with no source, edits or files: mcp_versions.py marks its
# body _settings_only) builds the latest version's text again. It may change no byte of the kernel's
# saved work, which can hold a person's newer text: a watched edit, a page save, a failed build's
# text, a posted tree. These checks run under the kernel's build lock, once in the build's
# staging, before the write gate opens, so a refused rebuild neither writes nor stops a running
# build, and again right after the gate, whose wait for a background build can be long, just before
# the write. A watched edit does not take the build lock, so that last check and the write run
# together under the kernel's source lock, which the watch sync takes for its write
# (items.heads.source_lock).

def _unbuilt_work(name: str, why: str) -> Reply:
    """The refusal. One that comes after the write gate stopped a background phase B says what
    became of that build's upgrade (recompile._retire_stopped)."""
    from .validate import refuse
    return refuse(409, "request", "unbuilt_work",
                  f"no source sent, and {name!r}'s saved work is not its latest version's: {why}, so a "
                  "rebuild of that version's text would overwrite it. Nothing was written.",
                  hint="send the text you want built as source (or files {relpath: text} with main), "
                       "with the settings: the saved file is in artifact_slice {name, fields: "
                       "[\"orig_source\"]}")


def _saved_source_changed(cfg: _OpConfig, name: str, kdir: str, source: str,
                          pending: str) -> Optional[str]:
    """Why rebuilding ``source`` (written as ``pending``, its unroll rewrite) as ``name``'s one source
    would change its saved work, or None. Where the build record is of this very text
    (``posted_sha256``), the saved ``.cu`` and its inline-SASS ``.orig`` twin must be what that
    build wrote, which covers both rewrites without redoing them; with no such record they must be
    the text this build writes, with no twin. A saved file that is missing holds nothing to lose."""
    doc = tree_record.read(cfg.workdir, name)
    # a tree left beside a later single source is not saved work: only the posted tree, or a record
    # that its last build was of the tree, says so
    if posted_tree.saved(cfg.workdir, name) is not None or (
            doc is not None and "source" not in doc and os.path.isdir(os.path.join(kdir, "tree"))):
        return "it holds a source tree, which a build of one source would set aside"
    leaves = {leaf: os.path.join(kdir, leaf) for leaf in (name + ".cu", name + ".cu.orig")}
    have = {leaf: path for leaf, path in leaves.items() if os.path.lexists(path)}
    want = pending.encode("utf-8")
    if doc is not None and doc.get("source") == name + ".cu" and (
            doc.get("posted_sha256") == source_sha256(source) if doc.get("posted_sha256")
            # a record from before posted_sha256: an inline-SASS build's twin is the text it built
            else doc["files"].get(name + ".cu.orig") == hashlib.sha256(want).hexdigest()):
        for leaf, path in have.items():
            if tree_record.file_sha(path) != doc["files"].get(leaf):
                return f"{leaf} changed since the latest version built it"
        return None
    if name + ".cu.orig" in have:
        return f"{name}.cu.orig holds inline-SASS text that no build record ties to the latest version"
    path = have.get(name + ".cu")
    if path is not None:
        same = not os.path.islink(path) and os.path.getsize(path) == len(want)
        if same:
            with open(path, "rb") as f:
                same = f.read() == want
        if not same:
            return f"{name}.cu is not the latest version's text"
    return None


def _saved_tree_changed(cfg: _OpConfig, name: str, posted, settings_only) -> Optional[str]:
    """Why rebuilding the posted tree ``posted`` as ``name`` would change its saved work, or None. The
    saved posted tree (every attempt saves its own) must be the version's own, whose digest
    propose_version sends (``settings_only["posted_sha256"]``; the request's main and include_dirs
    may differ, as settings), else ``posted``; and the tree on disk must be what the build record
    says the last build wrote: an edit there, an added file or one gone refuses."""
    kdir = os.path.join(cfg.workdir, name)
    tree = os.path.join(kdir, "tree")
    saved = posted_tree.saved(cfg.workdir, name)
    version = (settings_only.get("posted_sha256") if isinstance(settings_only, dict)
               else posted_tree.digest_sha(posted))
    if saved is not None and (version is None or posted_tree.digest_sha(saved) != version):
        return "its saved posted tree is a newer attempt's"
    if not os.path.isdir(tree) or not os.listdir(tree):
        return None
    doc = tree_record.read(cfg.workdir, name)
    if saved is None or doc is None or "source" in doc:
        return "its source tree is one no build record ties to the latest version"
    try:
        why = tree_record.differs(tree, doc["files"])
    except OSError as e:
        why = f"the tree is unreadable ({e})"
    return None if why is None else f"its source tree changed since the latest version built it ({why})"


def checked_include_dirs(requested, project_root: str):
    """``(dirs, their absolute paths, None)`` when each of ``requested`` is a clean, shell-safe
    relative directory under ``project_root``, else ``(None, None, a 400 reply)``. A pack import
    holds an imported version's include directories to it too (serve/store_ops.py)."""
    if requested is None:
        return None, [], None
    if not isinstance(requested, list) or not all(isinstance(d, str) and d for d in requested):
        return None, None, _bad("'include_dirs' must be a list of relative directory strings")
    from .validate import _relpath_error
    rel, absolute = [], []
    for d in requested:
        if d.startswith(("/", "\\")) or ".." in d.split("/"):
            return None, None, _bad(f"include_dirs entry {d!r}: only clean "
                                    "relative paths under the project tree")
        # each entry becomes an -I path the compiler passes through a shell, so it must carry no
        # shell metacharacter; the same shell-safe rule as a posted file name. "." is the tree root.
        if d != ".":
            why = _relpath_error(d)
            if why is not None:
                return None, None, _bad(f"include_dirs entry {d!r}: {why}")
        p_abs = (project_root if d == "." else os.path.realpath(os.path.join(project_root, d)))
        if not (p_abs == project_root or p_abs.startswith(project_root + os.sep)):
            return None, None, _bad(f"include_dirs entry {d!r} resolves outside the project tree")
        rel.append(d)
        absolute.append(p_abs)
    return rel, absolute, None


def _stage_single_file(cfg: _OpConfig, prep: dict, body: dict, unroll, _gate) -> Optional[Reply]:
    """The ``source`` form: one file, written by the caller once every check passed."""
    name, source = prep["name"], body.get("source")
    if body.get("include_dirs") is not None:
        return _bad("'include_dirs' rides the 'files' form only")
    if not isinstance(source, str) or not source.strip():
        return _bad("missing/empty 'source' (CUDA text)")
    from .. import include_guard
    why = include_guard.refusal({name + ".cu": source})
    if why is not None:
        return 400, why
    kdir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return _bad(dir_err)
    src_path = os.path.join(kdir, name + ".cu")
    project_root = body.get("project_root")
    if project_root is not None:
        project_root, err = _confined_project_root(cfg, project_root, src_path)
        if err is not None:
            return err
    try:
        pending_source, unroll1 = apply_unroll1(source, name, prep["arch"], unroll,
                                                defines=prep["defines"],
                                                read_source=prep["unroll_from_source"])
    except DirectiveError as e:
        return (400 if isinstance(e, HiddenDirective) else 200), e.refusal()
    if body.get("_settings_only"):
        why = _saved_source_changed(cfg, name, kdir, source, pending_source)
        if why is not None:
            return _unbuilt_work(name, why)
    stages.note(files=1)
    prep.update(src_path=src_path, project_root=project_root, build_workdir=cfg.workdir, extra={},
                tree_form=False, relpaths=None, main_rel=None, include_dirs=None, includes_abs=[],
                pending_source=pending_source, unroll1=unroll1,
                # the posted text, and its identity before any rewrite (serve/demo_state.py): a
                # compile error quotes its lines (recompile_persist.build_quote)
                posted_source=source, source_sha256=source_sha256(source))
    return None


def _confined_project_root(cfg: _OpConfig, project_root, src_path: str):
    """A single-file ``project_root``, resolved and confined -> ``(realpath, None)`` or a refusal.

    Confinement before existence, so an outside path never discloses whether it exists; otherwise
    every file the source includes under any ancestor lands in the artifact.
    """
    if not isinstance(project_root, str):
        return None, _bad("'project_root' must be a directory path string when given")
    from ..toolbox import visible_path
    # never a raw realpath: another person's live /proc/<pid>/root would raise where a dead pid's
    # resolves, so the reply would tell them apart (toolbox.visible_path)
    rp = visible_path(project_root)
    wd = os.path.realpath(cfg.workdir)
    if rp is None or not (rp == wd or rp.startswith(wd + os.sep)):
        return None, _bad(f"project_root {project_root!r} resolves outside the server workdir — "
                          "single-file sources build under the workdir; for a project elsewhere POST a "
                          "self-contained 'files' map instead")
    if not os.path.isdir(project_root):
        return None, _bad(f"project_root {project_root!r} is not a directory")
    sp = os.path.realpath(src_path)
    if not (sp == rp or sp.startswith(rp + os.sep)):
        return None, _bad(f"project_root {project_root!r} does not contain the server workdir where "
                          "the posted source is written — for multi-file sources POST a self-contained "
                          "'files' map instead")
    # the validated resolution: a symlink swapped later would point elsewhere
    return rp, None


def _build_options(cfg: _OpConfig, prep: dict, body: dict) -> Optional[Reply]:
    """The split, flags, lineinfo and verify options."""
    split, err = _split_options(body.get("split"))
    if err is not None:
        return err
    nvcc_flags, nvcc_from, err = _nvcc_flags(cfg, prep["name"], body)
    if err is not None:
        return err
    lineinfo_mode = body.get("lineinfo_mode", "project-first")
    if lineinfo_mode not in ("project-first", "deepest"):
        return _bad("'lineinfo_mode' must be 'project-first' or 'deepest'")
    lineinfo_files = body.get("lineinfo_files")
    if lineinfo_files is not None:
        if lineinfo_mode == "deepest":
            return _bad("'lineinfo_files' needs lineinfo_mode='project-first'")
        if (not isinstance(lineinfo_files, list) or not lineinfo_files
                or len(lineinfo_files) > 32
                or not all(isinstance(x, str) and x.strip() for x in lineinfo_files)):
            return _bad("'lineinfo_files' must be a non-empty list of <=32 project-relative paths")
    # Request > server setting > "full". The mode decides when phase B runs, never what a build may
    # claim; it is in the memo key so an off-mode artifact cannot replay for a full request.
    verify_mode = body.get("verify")
    if verify_mode is None:
        verify_mode = getattr(cfg, "verify_mode", "full") or "full"
    if verify_mode not in VERIFY_MODES:
        return _bad("'verify' must be one of " + ", ".join(VERIFY_MODES))
    # -D flags for the dependency scan only (a define can gate a #include); the parse and compile
    # get the tokens through `defines=`
    define_flags = defines_to_flags(prep["defines"])
    scan_flags = list(nvcc_flags or []) + define_flags if define_flags else nvcc_flags
    if scan_flags is not None:
        # the scans run phase A's command line, where each comma list of the build's flags is one option per path
        # (nvtools.split_search_lists, as pipeline.py writes it); the build records its flags as given
        from .. import nvtools
        scan_flags = nvtools.split_search_lists(scan_flags)
    # the workspace's own setting, never a request's: the page shows it and every build obeys it
    prep["library_depth"] = library_sources.depth(cfg.data_dir)
    prep.update(nvcc_flags=nvcc_flags, nvcc_from=nvcc_from, verify_mode=verify_mode,
                scan_nvcc_flags=scan_flags,
                build_kw=dict(split_salvage=split[0], split_focus=split[1], verify_kernels=split[2],
                              nvcc_flags=nvcc_flags, defines=prep["defines"], lineinfo_mode=lineinfo_mode,
                              lineinfo_files=lineinfo_files, split_builtins=split[3]))
    return None


def _nvcc_flags(cfg: _OpConfig, name: str, body: dict):
    """Request > stored build record (docs/LAUNCH_SETTINGS.md) > product default, resolved here so
    the memo key describes the flags that compile."""
    flags = body.get("nvcc_flags")
    source = "request" if flags is not None else "default"
    if flags is None:
        record, err = _stored_build(cfg, name, "nvcc_flags")
        if err is not None:
            return None, None, err
        recorded = launch_spec.resolved_nvcc_flags(record)
        if recorded is not None:
            flags, source = recorded, "launch_spec"
        else:
            flags = list(launch_spec.DEFAULT_NVCC_FLAGS)
    flags, why = validate_flags(flags, policy=cfg.nvcc_flags_policy)
    if why is not None:
        return None, None, _bad(why)
    return flags, source, None


def _split_options(split_body):
    """The optional ``split`` object -> ``((salvage, focus, verify_kernels, builtin_reads), None)`` or
    ``(None, refusal)``.

    ``verify_kernels`` scopes verification to those symbols, so an unviewed kernel's divergence
    cannot drag a many-kernel build through the salvage ladder.
    """
    if split_body is None:
        return ("files", None, None, True), None
    if not isinstance(split_body, dict):
        return None, _bad("'split' must be an object {mode?: files|fast, files?: [relpath...]}")
    unknown = set(split_body) - {"mode", "files", "builtin_reads", "verify_kernels"}
    if unknown:
        return None, _bad(f"'split': unknown keys {sorted(unknown)}")
    if not isinstance(split_body.get("builtin_reads", True), bool):
        return None, _bad("'split.builtin_reads' must be a boolean")
    mode = split_body.get("mode", "files")
    if mode not in ("files", "fast"):
        return None, _bad("'split.mode' must be 'files' or 'fast'")
    focus = _clean_str_list(split_body.get("files"))
    if focus is False:
        return None, _bad("'split.files' must be a non-empty list of project-relative paths")
    kernels = _clean_str_list(split_body.get("verify_kernels"))
    if kernels is False:
        return None, _bad("'split.verify_kernels' must be a non-empty list of mangled kernel symbols")
    salvage = "statement" if mode == "fast" else "files"
    return (salvage, focus, kernels, split_body.get("builtin_reads", True)), None


def _clean_str_list(value):
    """None when absent, the stripped strings, or False for anything but a non-empty string list."""
    if value is None:
        return None
    if not isinstance(value, list) or not value or \
            not all(isinstance(x, str) and x.strip() for x in value):
        return False
    return [x.strip() for x in value]


def _prepass(cfg: _OpConfig, prep: dict, body: dict) -> Optional[Reply]:
    """The inline-SASS pre-pass over the translation unit's staged files, main first.

    It runs after every byte is on disk and before the memo key: both identity-proof compiles and
    the key must see the marked twin. Every file of the unit is scanned (a raw token in a header
    must refuse); only .cu files are rewritten. A posted file the main does not include (another
    project target's .cu) is not compiled, so its blocks are not this build's.
    """
    src_path, main_rel = prep["src_path"], prep["main_rel"]
    files = [(src_path, main_rel if prep["tree_form"] else os.path.basename(src_path))]
    others = sorted((os.path.join(prep["project_root"], r), r)
                    for r in (prep["relpaths"] or []) if r != main_rel)
    others, err = _unit_files(prep, others)
    if err is not None:
        return err
    with stages.span("inline_sass"):
        info, err = inline_sass_build.inline_sass_prepass(cfg, prep["name"], files + others,
                                                          prep["arch"], stamps=prep.setdefault("source_stamps", {}))
    prep["inline_sass"] = info
    if err is None and info is not None:
        # The pre-pass rewrote the unit's sources where they lie, and the compiler reads those
        # bytes. The include guard read the posted text, so it reads the written text too: every
        # text of a build is then guarded in the form it is compiled in. It reads the whole tree as
        # it now lies, never the unit's files alone: an include is judged against the files posted
        # with it, and `others` may hold only the main's include closure (_unit_files).
        from .. import include_guard
        tree = ([(os.path.join(prep["project_root"], r), r) for r in prep["relpaths"] or []]
                if prep["tree_form"] else files)
        written = {}
        for path, rel in tree:
            try:
                with open(path, encoding="utf-8", errors="surrogateescape") as f:
                    written[rel] = f.read()
            except OSError:
                continue
        why = include_guard.refusal(written, prep.get("include_dirs") or [])
        if why is not None:
            inline_sass_build.drop_staged_inline_sass(cfg, prep["name"])
            return 400, why
        err = _stale_prepass(cfg, prep, body, info)
        if err is None and int(info.get("blocks") or 0) > 0:
            _start_assembler_beside(prep["arch"])
    return err


#: the archs whose assembler server this process started beside a build (_start_assembler_beside): once each
_ASSEMBLER_BESIDE: set = forksafe.fresh(set())


def _start_assembler_beside(arch: str) -> None:
    """Start the inline-SASS engine's assembler server for ``arch`` on a thread, beside the compile, for a build
    whose __sass__ blocks passed every check of the pre-pass: its patch binds with it, and a worker forked from the
    warm parent has none of its own, so a new kernel's first patch started it inside its bind (0.8 s of bind
    against 0.17 s for the second patch, on a 2-CPU box, measured 2026-12-17). It starts only where the engine is
    resident (start_assembler), so it loads no schema beside the compile, once per process and arch, since the
    server then runs, and as a worker's own assembler start (op_worker._prewarm_phases), never where warm-ups are
    off (KERNELSCOPE_NO_PREWARM) or on a busy box (op_worker._box_busy). Never raises."""
    from . import background_work
    from .inline_sass_warm import start_assembler
    from .op_worker import _box_busy
    with contextlib.suppress(Exception):
        if arch in _ASSEMBLER_BESIDE or os.environ.get("KERNELSCOPE_NO_PREWARM") or _box_busy():
            return
        _ASSEMBLER_BESIDE.add(arch)
        background_work.start_warm_up("build-assembler", start_assembler, arch)


def _unit_files(prep: dict, others: list):
    """``others`` cut to the files the main's translation unit reads -> ``(files, None)`` or
    ``(None, refusal)``. The preprocessor's closure (the memo key's own ``nvcc -M``) is asked only
    when a file besides the main carries a KernelScope token; when it is unknown, which blocks are
    this build's is unknown, so the build refuses."""
    tokened = [r for p, r in others if inline_sass_build.carries_token_bytes(p)]
    if not tokened:
        return others, None
    with stages.span("deps"):
        closure, why = buildmemo.include_closure(
            prep["src_path"], arch=prep["arch"], nvcc_flags=prep["scan_nvcc_flags"],
            includes=prep["includes_abs"] or None, root=prep["project_root"])
    if closure is None:
        return None, (200, {
            "ok": False, "stage": "inline-sass", "code": "include_closure_unknown", "name": prep["name"],
            "error": (f"the project files {tokened} carry CUDA Explorer tokens, and which of them "
                      f"{prep['main_rel']!r} includes is unknown: {why}. The build refused rather than "
                      "guess which __sass__ blocks are its own")})
    return [(p, r) for p, r in others if os.path.realpath(p) in closure], None


def _stale_prepass(cfg: _OpConfig, prep: dict, body: dict, info: dict) -> Optional[Reply]:
    """Refuse when the pre-pass read other bytes than the posted ones: the store would patch stale
    body rows. Fail closed."""
    originals = info.get("originals") or {}
    # a tree's pre-pass labels are its posted relpaths (materialize writes exactly those keys)
    want_of = ({label: (body.get("files") or {}).get(label) for label in originals} if prep["tree_form"]
               else {info.get("main_label"): prep["pending_source"]})
    for label, want in want_of.items():
        got = originals.get(label)
        if isinstance(want, str) and got == want:
            continue
        got_sha = _short_sha(got or "")
        want_sha = _short_sha(want) if isinstance(want, str) else "unmapped"
        inline_sass_build.drop_staged_inline_sass(cfg, prep["name"])
        return 500, {
            "ok": False, "stage": "inline-sass",
            "code": "stale_prepass", "name": prep["name"],
            "error": (
                f"the inline-SASS pre-pass read bytes that are not this request's posted source for "
                f"{label!r} (prepass sha {got_sha}, posted sha {want_sha}) — refused, nothing was "
                "staged: patching from these manifests could write STALE __sass__ bodies into the cubin")}
    return None


def _short_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()[:16]


def raw_dep_paths(hint):
    """The scan's raw dependency paths, when its hint carries them."""
    return hint[3] if isinstance(hint, tuple) and len(hint) == 4 else None


def _key_memo(cfg: _OpConfig, prep: dict, t_request_wall: float) -> None:
    """Key the memo on what was just written. The key refuses a documented field left out
    (buildmemo.KEY_FIELDS), so a new option forgotten here raises instead of serving stale builds.
    """
    kw, root = prep["build_kw"], prep["project_root"]
    # the scans below run beside the build, so a phased recompile's stop kills them with it
    stop = op_stop.of(cfg)
    cancel = stop.is_set if stop is not None else None
    # every compile of this build uses the choice read now (memo or not)
    choice = nvrtc_path.begin_build(prep["src_path"])
    with stages.span("memokey"), stages.part("memokey:sources"):
        if prep["tree_form"]:
            sources = buildmemo.tree_digest(root, list(prep["relpaths"] or []))
            memo_main = prep["main_rel"]
        else:
            memo_main = os.path.basename(prep["src_path"])
            sources = {memo_main: buildmemo.file_digest(prep["src_path"])}
    prep.update(memo_key=None, memo_material=None, sources_fp=None, deps_async=None, deps=None,
                deps_hint=None, deps_shadow=None, deps_reused=False,
                deps_root=(os.path.realpath(root) if root
                           else os.path.dirname(os.path.realpath(prep["src_path"]))))
    # The includes are the other half of the unit: ~0.19 s of `nvcc -M` keeps a header edit from
    # replaying the pre-edit cubin. A failed scan turns the memo off rather than keying blind;
    # with the memo already off, the scan is skipped.
    ok, why = buildmemo.memoizable(prep["nvcc_flags"])
    if ok:
        with stages.span("memokey"), stages.part("memokey:toolchain"):
            ok, why = buildmemo.toolchain_identified()
    if ok:
        with stages.span("memokey"), stages.part("memokey:known"):
            prep["sources_fp"] = buildmemo.sources_fingerprint(sources)
            fresh = not buildmemo.sources_known(buildmemo.kernel_dir(cfg.workdir, prep["name"]),
                                                prep["sources_fp"])
        if fresh:
            prep["deps_async"] = _start_dependency_scan(prep, t_request_wall, cancel)
        else:
            deps_why = _reuse_or_scan_dependencies(cfg, prep, cancel)
            if prep["deps"] is None:
                ok, why = False, deps_why
    # what the record step checks the build's compiles against (nvrtc_path.memo_mismatch)
    prep["memo_compiler"] = nvrtc_path.memo_identity(choice, prep["arch"])
    material = dict(
        name=prep["name"], main=memo_main, project_root=root, sources=sources, arch=prep["arch"],
        nvcc_flags=prep["nvcc_flags"], defines=prep["defines"], include_dirs=prep["include_dirs"],
        opt_ptxas="-O3", lineinfo_mode=kw["lineinfo_mode"], lineinfo_files=kw["lineinfo_files"],
        split_mode=kw["split_salvage"], split_files=kw["split_focus"],
        verify_kernels=kw["verify_kernels"], split_builtins=kw["split_builtins"],
        verify_mode=prep["verify_mode"], library_depth=prep["library_depth"],
        # neither lever exists yet; keyed so an old entry cannot answer for one that lands later
        split_inline_helpers=False, focus=None,
        compiler=prep["memo_compiler"],
        # the authored tree: `sources` hashes the files after the unroll transform and the pre-pass
        posted_tree=posted_tree.digest_sha(prep.get("posted_tree")))
    # a second memokey segment, not an enclosing one, so `deps` stays visible
    with stages.span("memokey"), stages.part("memokey:material"):
        if prep["deps_async"] is None:
            # kept, so a build shed after the memo can key itself as the "off" build it is (recompile._shed_if_busy)
            prep["memo_material"] = buildmemo.build_material(deps=prep["deps"], **material)
            prep["memo_key"] = buildmemo.memo_key(prep["memo_material"])
        else:
            # Freeze the non-deps material now: it samples live toolchain identities, which must
            # describe the toolchain about to compile, not the one installed at persist time.
            prep["memo_material"] = buildmemo.build_material(deps=None, **material)
    prep.update(memo_ok=ok, memo_skip_why=why)
    if not prep["tree_form"] and prep["deps"] is None:
        # the record's own scan, from before the compile, when the memo's gives none now: a
        # memo that is off runs none, and the background one may fail (serve/tree_record.py)
        prep["beside_scan"] = buildmemo.BesideScan(
            prep["src_path"], arch=prep["arch"], nvcc_flags=prep["scan_nvcc_flags"],
            includes=prep["includes_abs"] or None, root=prep["project_root"], t0=t_request_wall,
            cancel=cancel)


def _start_dependency_scan(prep: dict, t_request_wall: float, cancel=None):
    """Sources never recorded cannot hit (every keystroke edit), so their scan runs on a thread
    and finalize_memo finishes the key at persist time."""
    root, deps_root, tree_form = prep["project_root"], prep["deps_root"], prep["tree_form"]

    def shadow_probe(scan):
        # taken on the scan thread as the scan returns: after the build it is too late to see
        # the resolution the compiler used
        return buildmemo.shadow_material(scan.rows, raw_dep_paths(scan.hint), deps_root,
                                         tree_form, [deps_root])
    return buildmemo.AsyncDepScan(
        prep["src_path"], root=root, arch=prep["arch"],
        nvcc_flags=prep["scan_nvcc_flags"], opt_ptxas="-O3",
        includes=prep["includes_abs"] or None,
        shadow_probe=shadow_probe,
        # the write-during-scan sweep must not flag files this request materialized
        exclude=([os.path.join(root, r) for r in (prep["relpaths"] or [])]
                 if tree_form else [prep["src_path"]]),
        t0=t_request_wall, cancel=cancel)


def _reuse_or_scan_dependencies(cfg: _OpConfig, prep: dict, cancel=None) -> str:
    """Known sources re-prove a recorded scan without running the compiler when they can; fills
    the ``deps*`` keys and returns why the scan failed, if it did. ``cancel``: the build's stop,
    which kills the scan's nvcc when the reuse fails and the compiler runs."""
    includes = prep["includes_abs"] or None
    with stages.span("deps"):
        scan = buildmemo.reuse_scan(
            buildmemo.kernel_dir(cfg.workdir, prep["name"]), prep["sources_fp"], root=prep["deps_root"],
            includes=includes, arch=prep["arch"],
            nvcc_flags=prep["scan_nvcc_flags"], opt_ptxas="-O3",
            include_dirs=prep["include_dirs"], tree_form=prep["tree_form"])
        if scan is not None:
            prep["deps_reused"] = True
            stages.note(deps="reused")
        else:
            scan = buildmemo.dependency_digest(
                prep["src_path"], root=prep["project_root"], arch=prep["arch"],
                nvcc_flags=prep["scan_nvcc_flags"], opt_ptxas="-O3", includes=includes,
                cancel=cancel)
    # the persist re-proves this include-shadow state and refuses a memo mapping on any move
    shadow = scan.shadow
    if shadow is None and scan.rows:
        shadow = buildmemo.shadow_material(scan.rows, raw_dep_paths(scan.hint), prep["deps_root"],
                                           prep["tree_form"], [prep["deps_root"]])
    prep.update(deps=scan.rows, deps_hint=scan.hint, deps_shadow=shadow)
    return scan.why


def finalize_memo(prep: dict) -> None:
    """Finish a deferred dependency scan into the memo key over the same frozen material.

    A failed scan turns the memo off with its reason, never a key that silently omits the headers.
    """
    holder = prep.get("deps_async")
    if holder is None:
        return
    scan = holder.result()
    prep.pop("deps_async", None)
    prep["deps"] = scan.rows
    prep["deps_hint"] = scan.hint
    # the probe the scan thread took; this runs after the build and must not measure its own state
    prep["deps_shadow"] = scan.shadow
    material = dict(prep.pop("memo_material"),
                    deps=(None if scan.rows is None else [list(d) for d in scan.rows]))
    with stages.span("memokey"):
        prep["memo_key"] = buildmemo.memo_key(material)
    if prep.get("memo_ok") and scan.rows is None:
        prep["memo_ok"], prep["memo_skip_why"] = False, scan.why
        if prep.get("memo_state") == "miss":
            prep["memo_state"] = "off"
            stages.note(memo="off")
