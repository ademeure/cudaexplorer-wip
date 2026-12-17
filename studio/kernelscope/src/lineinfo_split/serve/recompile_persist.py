"""The transactional tail every recompile path shares: the one-shot build, a memo replay, the phased
upgrade and a frozen replay commit through `persist_artifact`, the one writer of ``<name>.json``.

Only the verified artifact is persisted. The commit order makes every kill point refusable: stage
the artifact invisibly, empty the patch stack, swap the cubin, promote the inline-SASS store
stamped with that cubin (docs/INLINE_SASS_CONTRACT.md §10), then rename the artifact visible. No
old patch record is ever addressable against the new pair.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from rsi_core.io import put_in_place


from .. import (library_sources, localmem, nofollow, nvrtc_path, nvtools, operation_budget, posted_tree, requote,
                sassrange, stages, versions)
from ..versions import _canonical
from ..sasspatch import sha256_bytes
from ..names import RESERVED_NAME_CODE, RESERVED_NAME_HINT, reserved_name_error
from . import artifact_slice, buildmemo, inline_sass_build, launch_spec, patches, phase_a_runs, phased
from . import source_stamps, tree_record
from . import look_measure as _lm
from .op_schema_keys import NO_PROOF_MODES
from .patches import _PATCHES_SCHEMA, _generation, _load_patches, _patches_lock, _save_patches
from .plan_infile_layer import build_notes, restore_sidecar
from .recompile_prepare import finalize_memo, raw_dep_paths
from .unroll_view import unroll1_restore_view
from .validate import _OpConfig, _artifact_dir, _atomic_output

Reply = Tuple[int, dict]


@dataclass(frozen=True)
class BuildPublication:
    """What a committed (or phase-A) build tells its publisher, beside the reply."""
    name: str
    arch: str
    source_path: str
    cubin_path: Optional[str]
    artifact_file: str
    version_id: Optional[str]
    memo: str
    nvcc_flags: object
    unroll_mode: object
    upgrade_token: Optional[str] = None
    # the cubin's sha256 as the build hashed it under its lock: the file can be another build's
    # by the time the publisher reads it
    cubin_sha256: Optional[str] = None
    # the inline-SASS store it wrote, likewise: builds that differ only in __sass__ blocks share
    # a marker cubin
    inline_store_sha256: Optional[str] = None


def publish_build(prep: dict, reply: dict, artifact_file: str, memo: str, version_id: Optional[str],
                  cubin_path: Optional[str], upgrade_token: Optional[str] = None) -> None:
    """Hand the build's facts to the caller's publisher, if it passed one; once per build."""
    publish = prep.pop("_publish", None)
    if publish is not None:
        publish(BuildPublication(
            name=prep["name"], arch=prep["arch"], source_path=prep["src_path"],
            cubin_path=cubin_path, artifact_file=artifact_file, version_id=version_id, memo=memo,
            nvcc_flags=prep.get("nvcc_flags"), unroll_mode=(prep.get("unroll1") or {}).get("mode"),
            upgrade_token=upgrade_token, cubin_sha256=reply.get("cubin_sha256"),
            inline_store_sha256=reply.get("inline_sass_store_sha256")), reply)


class DeclineReplay(Exception):
    """A memo replay whose display cannot be refreshed to the posted source; the caller builds for real.

    Raised before anything is written. Accepting the replay would show the old ``__sass__`` body
    while the promoted manifest holds the new one, and the next inline patch reads the manifest.
    """

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


# Test-only: the kill-between-steps test raises here to simulate a crash mid-recompile.
_RECOMPILE_HOOK: Optional[Callable[[str], None]] = None


def _recompile_checkpoint(step: str) -> None:
    if _RECOMPILE_HOOK is not None:
        _RECOMPILE_HOOK(step)


# What a build compiles beside its arch: the same inputs that built for one arch compile for it again. A file
# entry is compared by its path and source only, since a stored build adds its split outputs (split_source,
# line_map) that a failed build never made.
_BUILD_INPUTS = ("orig_source", "nvcc_flags", "ptxas_opt")


def _file_inputs(art: dict):
    files = art.get("files")
    if not isinstance(files, list):
        return files
    return [(f.get("path"), f.get("orig_source")) if isinstance(f, dict) else f for f in files]


def _built_for(data_dir: Optional[str], name: Optional[str], art: dict) -> Optional[str]:
    """The arch the kernel's stored build compiled these same inputs (source, files and flags) for, or None.
    The page offers that arch's GPU as proven to compile it, never guessed (livestatus.js archLacks): a clean
    editor is no proof, since a define in the build settings changes what compiles. A stored build that is
    missing, unreadable, for the same arch or of other inputs is None."""
    if not data_dir or not name:
        return None
    try:
        stored = versions.read_artifact(data_dir, name)
    except (OSError, ValueError):
        return None
    arch = stored.get("arch") if isinstance(stored, dict) and stored.get("compiled") is True else None
    if not isinstance(arch, str) or not arch or arch == art.get("arch"):
        return None
    same = all(stored.get(k) == art.get(k) for k in _BUILD_INPUTS) and _file_inputs(stored) == _file_inputs(art)
    return arch if same else None


def build_quote(cfg: _OpConfig, prep: dict) -> requote.QuoteContext:
    """The person's posted files, under the directories a build's compiles read them in."""
    from ..pipeline import compiled_trees
    src = prep["src_path"]
    trees = compiled_trees(prep["build_workdir"], src, prep.get("tree_form", False), prep.get("project_root"))
    tree = prep.get("posted_tree")
    posted = (tree["files"] if tree is not None
              else {os.path.relpath(os.path.realpath(src), trees[0]): prep.get("posted_source")})
    return requote.for_reader(cfg, posted, trees)


def artifact_or_error(art, elapsed_ms: int, cfg: _OpConfig, prep: dict):
    """-> ``(art, None)`` or ``(None, refusal)``; a compile failure is the same 200 from every phase. The
    compiler's messages carry their source lines (:func:`build_quote`), and an arch refusal also says which
    arch the stored build of the same inputs had."""
    if not isinstance(art, dict):
        return None, (200, {
            "ok": False, "stage": "pipeline",
            "error": f"build_artifact returned {type(art).__name__}, expected the artifact dict"})
    if not art.get("compiled", False):
        stderr = requote.requote(art.get("compile_stderr", ""), build_quote(cfg, prep))
        out = {"ok": False, "stage": "compile", "elapsed_ms": elapsed_ms,
               "stderr": nvtools.clip_stderr(stderr)}
        # the page names the arch and offers a GPU that has it (livestatus.js), rather than a bare ptxas line
        refused = nvtools.arch_refusal(art.get("compile_stderr"), art.get("arch"))
        if refused:
            built = _built_for(cfg.data_dir, prep["name"], art)
            out["arch_refused"] = dict(refused, built_for=built) if built else refused
        return None, (200, out)
    return art, None


def merge_json_index(path: str, schema: str, list_key: str, entry: dict,
                     match_key: str = "file", snapshot: bool = False) -> Optional[dict]:
    """Insert or replace one entry in an index file under the CLI writers' lock, keeping the rest.

    ``snapshot=True`` also returns a copy of the merged catalog taken inside the lock.
    """
    from ..cli import _locked_json_index
    snap = None
    # no fsync: the catalog is replaced whole by rename, and one fsync on the RAID costs 10-500 ms
    with _locked_json_index(path, schema, list_key, fsync=False) as idx:
        idx[list_key] = ([e for e in idx[list_key] if e.get(match_key) != entry[match_key]] + [entry])
        if snapshot:
            snap = json.loads(json.dumps(idx))
    return snap


def put_picker_row_for_reply(data_dir: str, entry: dict, with_catalog: bool) -> Optional[dict]:
    """Make ``entry`` its kernel's picker row, unless a new version wrote and emptied it
    (versions.snapshot_version's ``picker_row``); with ``with_catalog`` also return the whole
    catalog as ``D/index.json`` holds it after the write, else None.

    The web UI asks for the catalog on every build (``inline_artifact``) and refills its kernel
    picker from it in place of a GET of ``data/index.json`` (webui/app.js:refreshIndex), so the
    reply carries every kernel's row (but see :func:`_catalog_and_reply`). It is read from the
    index view, which the build's write keeps
    current at the cost of the change, rather than from every kernel's picker head. The view is read
    after the heads lock is released; None (the page then fetches the view) when it cannot be."""
    from ..catalog_heads import put_picker_row
    from .. import items
    from ..items import views
    if entry:
        put_picker_row(data_dir, entry)
    if not with_catalog:
        return None
    for _attempt in range(2):         # a delete's sweep may unlink the view between the two calls
        try:
            with views.open_file(os.path.join(data_dir, "index.json"), "rb") as f:
                doc = json.load(f)
        except FileNotFoundError:
            continue
        except (OSError, ValueError, items.ItemError):
            return None
        return doc if isinstance(doc, dict) else None
    return None


def origin_block(cfg, name: str) -> Optional[dict]:
    """The version ``<name>.json`` resolves to now (the one this build replaces), or None.

    Read just before ``snapshot_version``, which moves the alias to this build.
    """
    try:
        prev = versions.alias_version_id(cfg.data_dir, f"{name}.json")
    except Exception:
        return None
    if not isinstance(prev, str) or not prev:
        return None
    return {"parent_version_id": prev}


@contextlib.contextmanager
def compile_generation_transition(cfg: _OpConfig, name: str, *, arch: str, has_cubin: bool,
                                  files: Optional[dict] = None):
    """Turn one compile generation into the next, atomically against every patch writer.

    Yields how many patch records the reset invalidated and the map of staged files (final path ->
    staging file); the caller swaps the cubin and replaces the artifact inside the block. All three steps hold the patches lock, or a patch worker could
    publish a record built on the old cubin in between. A worker that read the old cubin before the
    transition is refused by the generation bump.

    ``files`` (final path -> bytes) are staged beside their paths and flushed in one wave with the
    reset stack, under the lock, so a kill while waiting for it leaves no staging file, and before
    the reset, so a failure there leaves the old pair with its patches. The caller renames each
    into place inside the block (put_in_place); whatever is still staged when it ends is removed.

    The caller must hold the kernel's build lock (buildlock.build_lock), the one lock keyed by
    the data directory: the patches lock is keyed by the work directory, and the artifact's
    staging name in the data directory is safe only while one writer at a time stages it.
    """
    from .. import items
    if not items.heads.kernel_lock_held(items.heads.kernel_lock_path(cfg.data_dir, name)):
        raise RuntimeError(f"a generation transition of {name!r} needs its build lock held "
                           "(buildlock.build_lock)")
    staged = {}
    with _patches_lock(cfg.workdir, name):
        try:
            pj = _load_patches(cfg.workdir, name)
            # the retired records stay findable through the versions they made: each carries the
            # history slice that re-adopts it (patch_stack.version_slice), so "Work from here"
            # needs no copy of this file
            invalidated = len(pj.get("patches", {}))
            path, text, _ = patches._patches_payload(cfg.workdir, name, {
                "schema": _PATCHES_SCHEMA, "name": name,
                "base_cubin": (name + ".cubin") if has_cubin else None,
                "arch": arch,
                "next_id": pj.get("next_id", 1),  # old .pN names stay unique
                "generation": _generation(pj) + 1,
                "stack": [], "patches": {}})
            with stages.span("persist:stage"):
                nofollow.stage_files(staged, {path: text.encode(), **(files or {})})
            with stages.span("persist:stack"):
                operation_budget.left()         # an expired budget resets nothing
                put_in_place(staged, path)
            yield invalidated, staged
        finally:
            for tmp in staged.values():
                with contextlib.suppress(OSError):
                    os.unlink(tmp)


@dataclass(frozen=True)
class _Target:
    """Where a build lands: the data dir's artifact and the workdir's base cubin."""
    fname: str               # <name>.json
    out_path: str            # written only when ``plain``
    plain: bool              # a data dir without an item store, whose artifact is <name>.json
    split_cubin: str         # the cubin this build made (or the replay's frozen one)
    has_cubin: bool
    dest: str                # <workdir>/<name>/<name>.cubin
    cubin_rel: Optional[str]


@dataclass
class _Committed:
    """What the commit did, for the catalogs and the reply."""
    target: _Target
    art: dict
    unchanged: bool                   # a replay proven byte-identical on disk: nothing rewritten
    body_only: bool
    body_only_why: Optional[str]
    new_cubin_bytes: Optional[bytes]
    art_blob: Optional[bytes]
    proven_cubin_sha: Optional[str]   # the replay's descriptor sha for the cubin
    patches_invalidated: int = 0
    store_warning: Optional[str] = None
    art_sha: Optional[str] = None             # the sha of art_blob


def persist_artifact(cfg: _OpConfig, prep: dict, art: dict, elapsed_ms: int,
                     *, memo_cubin: Optional[str] = None,
                     memo_version: Optional[dict] = None) -> Reply:
    """Commit a verified artifact, then the catalogs and the reply.

    ``memo_cubin`` is the frozen version-store cubin a memo replay republishes, ``memo_version``
    its proven descriptor; the tail is otherwise identical, since skipping it would reopen the
    stale-patch window. The one exception: a replay whose bytes are stat-proven already in place
    skips rewriting them (the stack reset, index merge and history still run). A saved build whose
    split search left statements whole starts its background refine last (serve/split_refine.py).
    """
    # The refine's recipe names host paths: it never reaches the written artifact or the reply.
    refine_recipe = art.pop("_split_refine", None)
    # Phase A is never the artifact: the patch stack, the split cubin and the version snapshot are
    # all keyed to the identity proof it lacks.
    if art.get("phase") == phased.PHASE_UNSPLIT or art.get("upgrade_pending"):
        return 500, {
            "ok": False, "stage": "internal",
            "error": "refusing to persist a phase-A (unsplit, UNVERIFIED) artifact as the artifact of record "
                     "— the patch stack, the persisted split cubin and the version snapshot are all keyed to "
                     "the verified build"}
    # A save that landed while the build ran keeps its text: the build keeps nothing of its own,
    # no memo entry, artifact or record (serve/source_stamps.py). An upgrade checks
    # before it announces its verdict, and that check stands for this persist.
    saved = None if prep.pop("_sources_checked", False) else source_stamps.checked(cfg, prep)
    if saved is not None:
        return saved
    # A replay's displayed texts, read before the restore can rewrite them to this request's: the
    # body-only comparison would otherwise read its own posted text back.
    replay = (inline_sass_build.replay_texts(prep, art)
              if memo_cubin is not None and prep.get("inline_sass") else None)
    target, err = _target(cfg, prep, memo_cubin)
    if err is not None:
        return err
    # the in-file plans this build will hold, in place before anything commits: one that cannot be
    # written refuses the build, so no plan evaluated from an older block outlives it; a build that
    # then does not commit puts the old one back
    sidecar, err = _swap_infile_plans(cfg, prep, art)
    if err is not None:
        return err
    try:
        # Inverse of the transform order (compile text = prepass(unroll(user))); both are idempotent.
        with stages.span("persist:restore"):
            inline_sass_build.mark_compiled_out(prep, art, target.split_cubin)
            art = inline_sass_build.inline_sass_restore_view(prep, art)
            art = unroll1_restore_view(prep, art)
        with stages.span("persist:memo_finalize"):
            finalize_memo(prep)
        # a replay names the compiler that built the version it republishes
        prep["compiler_record"] = (((memo_version or {}).get("build") or {}).get("compiler")
                                   if memo_version is not None
                                   else nvrtc_path.build_record(prep["src_path"]))
        done = _decide_writes(cfg, prep, art, target, memo_cubin, memo_version, replay)
        _stage_and_commit(cfg, prep, done)
        _record_tree(cfg, prep)
        entry = _index_entry(cfg, prep, done)
        version, version_warning, replaced = _snapshot(cfg, prep, done, entry, memo_version)
        # With an item store the version is the artifact, so the build is done only once it is saved.
        lost = version_warning is not None and not target.plain
        if not lost:            # the new artifact stays on screen, with or without a saved version
            _record_library_deps(cfg, prep)
        _after_commit(cfg, prep, done, memo_cubin, current=not lost)
    except BaseException:
        restore_sidecar(sidecar)
        raise
    if lost:
        restore_sidecar(sidecar)
        # The swapped cubin belongs to no version, so the current version's own goes back.
        versions.restore_current_cubin(cfg.data_dir, prep["name"], target.dest)
        # and the early actions of this build ran a program the kernel does not keep: void them, or
        # their marks would hold the window until it refuses every early run (phased._ACTIONS_CAP)
        voided = (phased.resolve_actions(cfg.workdir, prep["name"], prep["_upgrade_token"], False)
                  if prep.get("_upgrade_token") else [])
        return 500, {
            "ok": False, "stage": "version", "name": prep["name"], "code": "version_not_saved",
            "error": f"The build compiled, but its version could not be saved ({version_warning}), "
                     "so the kernel keeps its previous build. Its working patch stack was cleared, "
                     "and its traces and inline SASS refuse until it is built again.",
            "hint": "Build again. If it fails the same way, the store may be full or busy.",
            **({"voided_actions": voided} if voided else {})}
    if not target.plain:
        versions.retire_plain_artifact(cfg.data_dir, prep["name"])
    infile_fields = build_notes(prep)
    code, reply = _catalog_and_reply(cfg, prep, done, elapsed_ms, entry, version, version_warning,
                                     replaced)
    if sidecar is not None and sidecar.changed and code == 200:
        if prep.get("project_of"):
            # a project build evaluates once its index is stamped (project2._evaluate_infile_after_stamp)
            infile_fields["_infile_changed"] = list(sidecar.changed)
        else:
            # once the catalog knows the source, whose signature an evaluation reads
            infile_fields.update(evaluate_infile_plans(cfg, prep["name"], sidecar.changed))
    if infile_fields and isinstance(reply, dict):
        reply.update(infile_fields)
    # after the memo is recorded, so a refine that finishes at once forgets the entry this build made
    if code == 200 and reply.get("ok"):
        try:
            from .split_refine import clear_status, start_refine
            job = (start_refine(cfg, prep, done.art, refine_recipe, reply.get("version_id"))
                   if refine_recipe else None)
            if job is None:
                # no refine for this build: a "ready" left behind must not make the page build
                clear_status(cfg.workdir, prep["name"])
        except Exception:
            pass                       # a head start for the next build, never this build's failure
    return code, reply


def _target(cfg: _OpConfig, prep: dict, memo_cubin: Optional[str]):
    name = prep["name"]
    fname = f"{name}.json"
    # prepare_build's name guard refused this already; checked again where the paths are made, so
    # that no route to the artifact write can skip it
    why = reserved_name_error(name)
    if why is not None:
        return None, (400, {"ok": False, "stage": "request", "code": RESERVED_NAME_CODE,
                            "error": why, "hint": RESERVED_NAME_HINT})
    # The split cubin is what the panes show and the edit ops rewrite; a compile that yields none
    # drops the stale base cubin so editing reports "unavailable".
    from ..pipeline import build_dir
    split_cubin = memo_cubin or os.path.join(
        build_dir(prep["build_workdir"], prep["src_path"], prep.get("tree_form", False)), "split.cubin")
    has_cubin = os.path.exists(split_cubin)
    dest_dir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return None, (400, {"ok": False, "stage": "request", "error": dir_err})
    return _Target(fname=fname, out_path=os.path.join(cfg.data_dir, fname),
                   plain=versions.writes_plain_artifact(cfg.data_dir),
                   split_cubin=split_cubin, has_cubin=has_cubin,
                   dest=os.path.join(dest_dir, name + ".cubin"),
                   cubin_rel=os.path.join(name, name + ".cubin") if has_cubin else None), None


def _decide_writes(cfg: _OpConfig, prep: dict, art: dict, target: _Target,
                   memo_cubin: Optional[str], memo_version: Optional[dict],
                   replay) -> _Committed:
    """Whether a replay's bytes are already in place, and whether its display needs a refresh."""
    unchanged, proven_cubin_sha = False, None
    if memo_cubin is not None and isinstance(memo_version, dict):
        hashes = memo_version.get("hashes") or {}
        want_art_sha, proven_cubin_sha = hashes.get("artifact_sha256"), hashes.get("cubin_sha256")
        if memo_version.get("id") and want_art_sha and proven_cubin_sha and target.has_cubin:
            with stages.span("persist:proof"):
                try:
                    alias = versions.alias_version_id(cfg.data_dir, target.fname)
                except Exception:
                    alias = None
                # a version is never written again, so with an item store the alias naming the
                # replayed version proves the artifact
                unchanged = (alias == memo_version["id"]
                             and (not target.plain
                                  or versions.proven_sha(target.out_path) == want_art_sha)
                             and versions.proven_sha(target.dest) == proven_cubin_sha
                             # a version that lost its posted tree is published again with it
                             and (prep.get("posted_tree") is None
                                  or versions.holds_tree(cfg.data_dir, memo_version, prep["posted_tree"])))
    # Body-only fast path: a __sass__ body edit arrives as a replay with a stale display; refresh the
    # display and persist it as a new version over the same proven cubin. Gated on the replay, not
    # on `unchanged`, whose in-memory proofs a fresh worker lacks (it would replay the old display
    # silently right after a deploy).
    body_only = False
    body_only_why = prep.get("body_only_blocked_why")
    posted, shown, why = replay or (None, None, None)
    if why is not None:
        body_only_why = why
    elif replay is not None and shown != posted:
        try:
            with stages.span("persist:display_refresh"):
                art = inline_sass_build.refresh_inline_sass_display(prep, art)
        except Exception as exc:
            raise DeclineReplay(
                f"the memo replay's display could not be refreshed to the posted __sass__ body "
                f"({type(exc).__name__}: {exc}) — the replay was declined and this build "
                "compiled for real") from exc
        body_only, unchanged = True, False      # the artifact of record changes
    if unchanged:
        stages.note(persist="unchanged")
    elif body_only:
        stages.note(persist="body_only")
    return _Committed(target=target, art=art, unchanged=unchanged, body_only=body_only,
                      body_only_why=body_only_why, new_cubin_bytes=None, art_blob=None,
                      proven_cubin_sha=proven_cubin_sha)


def _stage_and_commit(cfg: _OpConfig, prep: dict, done: _Committed) -> None:
    """Run the generation transition: stage the artifact and the cubin and flush them with the
    reset stack, reset the stack, swap the cubin, promote the store, rename the artifact visible
    (compile_generation_transition stages and cleans up). When the data and work directories
    share a filesystem, the renames' directories sync once, at the end; across two, each syncs
    right after its rename, which keeps their order through a crash (nofollow.dir_syncs)."""
    target, art, name = done.target, done.art, prep["name"]
    writes = {}                     # final path -> its new bytes
    if not done.unchanged:
        # The artifact records the sha of the exact bytes the swap writes, read once here. The run
        # gate holds the cubin on disk to it, so a build cut off before the rename refuses.
        if target.has_cubin:
            with open(target.split_cubin, "rb") as src:
                done.new_cubin_bytes = src.read()
        art["cubin_sha256"] = (sha256_bytes(done.new_cubin_bytes)
                               if done.new_cubin_bytes is not None else None)
        if prep.get("shed"):
            # A busy box dropped this build's optional compiles (box_level.shed): the page says so in their
            # place. Only a build that was shed sets it. Nothing clears it: a shed build is never a memo
            # entry (recompile._shed_if_busy), so no replay carries the word to another request, and a
            # version put back by Undo keeps the artifact it was saved with.
            art["shed"] = prep["shed"]
        if prep.get("posted_tree") is not None:
            # in the artifact, so the version id covers the whole posted tree (lineinfo_split/posted_tree.py)
            art["posted_tree"] = posted_tree.digest(prep["posted_tree"])
        # One canonical serialization feeds the artifact, the version copy and the version hash
        # (three serializations of a multi-MB artifact cost 1.6 s).
        with stages.span("persist:artifact_write"):
            if art.get("inline_sass"):
                inline_sass_build.refuse_synthetic_part_rows(art)
            done.art_blob = _canonical(art)
        if target.plain:
            writes[target.out_path] = done.art_blob
        if target.has_cubin:
            writes[target.dest] = done.new_cubin_bytes
    with nofollow.dir_syncs(cfg.data_dir, os.path.dirname(target.dest), span="persist:dir_syncs"), \
            compile_generation_transition(cfg, name, arch=prep["arch"], has_cubin=target.has_cubin,
                                          files=writes) as (invalidated, staged):
        done.patches_invalidated = invalidated
        _recompile_checkpoint("after-stack-reset")
        with stages.span("persist:cubin"):
            _swap_cubin(target, done, staged)
        # Promote the store stamped with the served cubin's sha: a kill between the swap and
        # this leaves a mismatched stamp, which refuses. An unchanged replay promotes against
        # the proven sha; passing None would delete the live store on every no-change rebuild.
        with stages.span("persist:inline_sass_store"):
            done.store_warning = inline_sass_build.promote_inline_sass_store(
                cfg, prep, name, done.new_cubin_bytes,
                cubin_sha=(done.proven_cubin_sha if done.unchanged else None))
        _recompile_checkpoint("after-cubin-swap")
        if not done.unchanged:
            # Proven from the bytes just written, never the replay's claim: a body-only refresh
            # changed them, and a wrong proof would let the snapshot reuse the old version.
            done.art_sha = sha256_bytes(done.art_blob)
            if target.plain:
                put_in_place(staged, target.out_path)     # the artifact is now visible
                versions.record_proof(target.out_path, done.art_sha)
            _record_facts(target, art, done.art_sha, len(done.art_blob))


def _record_facts(target: _Target, art: dict, art_sha: str, art_bytes: int) -> None:
    """The artifact's small facts beside it, bound to its bytes, so the first run after this
    build reads them instead of parsing the whole document (1.1-1.4 s on the llama1b megakernel).
    Best effort: without the record, or with one another writer left, the run parses as before."""
    # any failure, the op budget's expiry in _atomic_output included, must not fail a build
    # whose artifact is already visible
    with contextlib.suppress(Exception), stages.span("persist:artifact_facts"):
        from .run.kernel_source import FACTS_FILE, facts_record
        with _atomic_output(os.path.join(os.path.dirname(target.dest), FACTS_FILE), "wb",
                            fsync=False) as f:
            f.write(facts_record(art, art_sha, art_bytes))


def _swap_cubin(target: _Target, done: _Committed, staged: dict) -> None:
    """Rename the staged cubin into place, or drop a stale one when this build made none."""
    if done.unchanged:
        return                            # proven byte-identical on disk
    if target.has_cubin:
        # no budget check here: the cubin is staged and flushed, and the stack is already reset,
        # so refusing now would only strand the reset stack with the old cubin and artifact
        put_in_place(staged, target.dest)
        if done.proven_cubin_sha:
            versions.record_proof(target.dest, done.proven_cubin_sha)   # the next replay may skip the copy
    elif os.path.lexists(target.dest):
        os.remove(target.dest)


def _record_tree(cfg: _OpConfig, prep: dict) -> None:
    """Record the tree this build compiled, or its single source, with the cubin it committed,
    still under the build lock, for the traces that compile it again (serve/tree_record.py).
    """
    name = prep["name"]
    try:
        cubin = patches._find_cubin(cfg, name)
        sha = None
        if cubin is not None:
            with open(cubin, "rb") as f:
                sha = sha256_bytes(f.read())
        with stages.span("persist:tree_record"):
            if prep.get("tree_form"):
                tree_record.record(cfg.workdir, name, prep["project_root"], sha,
                                   files=prep.get("_record_files"))
            else:
                beside, why = _files_beside(prep)
                # the version's build block keeps them, or why there are none to trust
                prep["_beside"], prep["_beside_unknown"] = (beside, None) if why is None else (
                    None, why)
                tree_record.record_source(cfg.workdir, name, prep["src_path"], sha,
                                          refuse=prep.get("_source_refusal") or why,
                                          beside=beside, posted_sha256=prep.get("source_sha256"),
                                          files=prep.get("_record_files"))
    except OSError:
        pass        # the old record, of another cubin, stays: this build's traces refuse


def _library_deps(prep: dict) -> Optional[list]:
    """The library headers this build read, ``[[label, root, sha256]]``, from the memo's own rows:
    their sha256 was taken for the key, so nothing is read or hashed again, and a label is worked
    out once per worker process (library_sources.labeller). None with no rows (the memo off)."""
    rows, base = prep.get("deps"), prep.get("deps_root") or ""
    if not rows:
        return None
    return library_sources.dependency_rows(
        (r[0] if os.path.isabs(r[0]) else os.path.join(base, r[0]), r[1]) for r in rows) or None


def _record_library_deps(cfg: _OpConfig, prep: dict) -> None:
    """Keep the library headers this build read as the record of the version it put on screen
    (library_sources.record_deps), whether it made a new version or landed on one, a checkout's or
    an exact undo's replay of an earlier version included. A build with library headers off, or
    with no rows (the memo off), clears the record, so it is this build's list or nothing."""
    with stages.span("persist:library_deps"):
        library_sources.record_deps(cfg.workdir, versions.alias_kernel(prep["name"] + ".json"),
                                    _library_deps(prep) if prep.get("library_depth") else None)


def _files_beside(prep: dict) -> Tuple[Optional[dict], Optional[str]]:
    """The files a single-file build read beside its source, which its readers compile with it
    -> ``({relpath: sha256}, None)``, or why every reader refuses. Each comes from a
    scan taken before the compile, with the digest it read then: the memo's, when it scanned in
    step with the request, else the record's own scan of the device pass (prep["beside_scan"]).
    Each must still hold those bytes now, after the compile, or nothing says which of its texts
    the compile read. What this cannot see, as for the memo's background scan: a change made and
    undone within the build, and a file the compile read that is gone before the scan beside it
    reaches it (it starts before the compile and takes a fraction of its time). A put-back takes
    what its saved build recorded; a version keeps its first build's record, so one first built
    by a build that refused keeps refusing on a put-back, though a later build of the same bytes
    vouched for them, which costs a build and never a wrong compile."""
    src = prep["src_path"]
    name = os.path.basename(src)
    if prep.get("_frozen_replay"):
        saved = prep.get("_frozen_build") or {}
        if isinstance(saved.get("beside"), dict):
            return dict(saved["beside"]), None
        if saved.get("beside_unknown"):
            return None, (f"it was put back from a saved build, which could not say which files "
                          f"beside its source it read ({saved['beside_unknown']})")
    scan, rows, base = prep.get("beside_scan"), prep.get("deps"), prep.get("deps_root")
    if scan is not None:
        closure, why = scan.result()
    elif rows is not None and base:
        closure, why = {(r[0] if os.path.isabs(r[0]) else os.path.join(base, r[0])): r[1]
                        for r in rows}, ""
    else:
        closure, why = None, "no dependency scan ran before the compile"
    if closure is None:
        return None, (f"which files beside {name} its build read is unknown, because "
                      f"{why.splitlines()[0][:300] if why else 'its scan gave no answer'}")
    beside = tree_record.files_beside(src, closure)
    here = os.path.dirname(os.path.abspath(src))
    for rel, want in sorted(beside.items()):
        try:
            have = buildmemo.file_digest(os.path.join(here, rel))
        except OSError:
            have = None
        if have != want:
            return None, (f"{rel}, which {name}{tree_record.BESIDE}, "
                          + ("changed" if have else "was removed")
                          + " while the build ran, so nothing says which of its texts the build "
                            "read")
    if beside and prep.get("_frozen_replay"):
        # an older saved build recorded none, and the saved state keeps the source
        # alone, so nothing says these held the bytes it read
        return beside, (f"it was put back from a saved build, and the saved state does not keep "
                        f"{', '.join(sorted(beside))}, which it reads beside its source")
    return beside, None


def _swap_infile_plans(cfg: _OpConfig, prep: dict, art: dict):
    """``(SidecarSwap or None, refusal)``: the in-file plans of each built kernel a ``#plan`` block
    governs, put in place beside the kernel's plan files (serve/plan_infile_layer.py). A reference twin
    launches with its kernel's plans, so its blocks are never written there."""
    from .plan_infile_layer import swap_sidecar
    from .plan_names import plan_owner
    name = prep["name"]
    if "infile_plans" not in prep or plan_owner(cfg, name) != name:
        return None, None
    try:
        return swap_sidecar(cfg.workdir, name, (art.get("functions") or {}).keys(), prep["infile_plans"]), None
    except OSError as e:
        return None, (500, {"ok": False, "stage": "persist", "name": name, "code": "infile_plan_unrecorded",
                            "error": f"the build's #plan blocks could not be recorded beside its plans ({e}), "
                                     "so it was not kept: the kernel keeps its previous build",
                            "hint": "make the kernel's plans directory writable, then build again"})


def evaluate_infile_plans(cfg: _OpConfig, name: str, changed: list) -> dict:
    """Evaluate the plans whose block changed, as a save does -> the reply's ``infile_plan_errors`` and
    ``infile_plans_deferred`` (the count left to first use), each only when there is one."""
    from .plan_infile_layer import evaluate_layers
    with stages.span("persist:infile_plans"):
        ev = evaluate_layers(cfg, name, changed)
    out: dict = {}
    if ev.failed:
        out["infile_plan_errors"] = ev.failed
    if ev.deferred:
        out["infile_plans_deferred"] = ev.deferred
    return out


def _after_commit(cfg: _OpConfig, prep: dict, done: _Committed, memo_cubin: Optional[str],
                  *, current: bool = True) -> None:
    """The advisory accelerators, then the fast gate's bookkeeping. A build whose version was not
    saved (``current`` false) is not the kernel's artifact, so nothing warms its bytes."""
    name = prep["name"]
    fresh_cubin = current and done.target.has_cubin and not done.unchanged
    from rsi_core import serve_mode as _serve_mode
    if (fresh_cubin and not _serve_mode.cpu_only()
            and not os.environ.get("KERNELSCOPE_NO_PREWARM")):
        # Stage the cubin the next run dispatches (1-2 s of MCP round trips) in the user's think
        # time; outside the lock, since a network round trip must never hold the patch history.
        # Disabling prewarming also excludes this advisory upload.
        with contextlib.suppress(Exception):
            from ..mcp_exec import prestage_cubins
            with stages.span("persist:prestage"):
                prestage_cubins([done.new_cubin_bytes])
    # The next request is almost certainly /api/inline_sass on these bytes: pre-dump and pre-match
    # on a daemon thread, after the rename, since the warmer reads the artifact record.
    if (fresh_cubin and done.new_cubin_bytes is not None and done.store_warning is None
            and (prep.get("inline_sass") or {}).get("blocks")):
        with contextlib.suppress(Exception):
            from .inline_sass_warm import kick_build_warmers
            with stages.span("persist:warmers"):
                kick_build_warmers(cfg, name, done.new_cubin_bytes)
    # The phase-A runs held for this build read "landing" from here, not "superseded", while the
    # marker is gone and the verdict is not written yet (serve/phase_a_runs.py).
    if prep.get("_upgrade_token"):
        with contextlib.suppress(Exception):
            phase_a_runs.landing(cfg.workdir, name, prep["_upgrade_token"])
    # Drop the pending gate before the fallible catalog writes, or a corrupt index.json would leave
    # a wedge only manual repair clears.
    phased.clear_pending(cfg.workdir, name)
    # A proof that ran advances the fast/turnstile verdict window (serve/phased.py); a replay or an
    # off-mode build ran none (a verbatim "off" artifact carries an equivalence), and nor
    # did a same tree, whose cubin is the original's compile itself: that build still settles its early
    # actions and phase-A runs as a pass, because they ran the very bytes it persists.
    art = done.art
    if memo_cubin is None and prep.get("verify_mode") not in NO_PROOF_MODES and art.get("verify_mode") != "off" \
            and isinstance(art.get("equivalence"), dict):
        seq = prep.get("supersede_seq")
        if not (isinstance(seq, int) and phased.read_supersede(cfg.workdir, name) > seq):
            # an obsolete generation's pass could roll a real failure out of the window
            proof_ok = bool(art.get("verified"))
            prep["_proof_ok"] = proof_ok
            if not art.get("same_tree") and not phased.record_verdict(cfg.workdir, name, proof_ok) \
                    and not proof_ok:
                prep["_verdict_unrecorded"] = True
    phased.drop_name(name)
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(cfg.data_dir, phased.fast_artifact_file(name)))


def freshness_fields(cfg: _OpConfig, prep: dict) -> dict:
    """The fields of a build's index row that freshness reads (staleness.scratch_state): its
    pipeline, its build request and its working source. A pending phased build's marker keeps
    them too, so a run of its cubin is judged as its finished build would be."""
    from .. import __version__
    out = {"pipeline_version": __version__,
           "build_request": {"nvcc_flags": list(prep.get("nvcc_flags") or []),
                             "defines": list(prep.get("defines") or []),
                             "settings": dict(prep.get("settings_record") or {})}}
    if prep.get("define_sources"):
        out["build_request"]["define_sources"] = dict(prep["define_sources"])
    for key in ("lineinfo_mode", "lineinfo_files"):
        if key in prep.get("build_kw", {}):
            out["build_request"][key] = prep["build_kw"][key]
    if prep.get("source_sha256"):
        # The recorded working text may include a build transform. Compare it with itself
        # later, rather than mistake that transform for a saved user edit. The build's stamp
        # check read it under the source lock (serve/source_stamps.py), so a save landing since
        # is not taken for the text this build compiled.
        if "_working_source_sha256" in prep:
            sha = prep["_working_source_sha256"]
        else:
            from .demo_state import source_sha256
            from .staleness import working_source
            saved_source = working_source(cfg, prep["name"])
            sha = source_sha256(saved_source) if saved_source is not None else None
        if sha is not None:
            out["working_source_sha256"] = sha
    return out


def _index_entry(cfg: _OpConfig, prep: dict, done: _Committed) -> dict:
    """The picker row of this build, which its version's descriptor records too."""
    target, art, name = done.target, done.art, prep["name"]
    eq = art.get("equivalence") or {}
    index_entry = {
        "kernel": art.get("kernel", name), "arch": prep["arch"], "file": target.fname,
        "source": prep["src_path"], "compiled": True,
        "identical": eq.get("identical"),
        # a verify "off" build has no split, so its identical only compares its one cubin with
        # itself: the picker shows it as verbatim, never with the proof's tick (webui/app_nav.js). Said
        # either way, so only a row from before needs its build record (catalog_heads.picker_rows)
        "verbatim": _lm.is_verbatim(art),
        # a quick build proved nothing either: no tick for it (webui/app_nav.js)
        **({"quick": True} if art.get("quick") else {}),
        "stmts_transformed": art.get("stmts_transformed"),
        "live": True,
        # the webui's mega-artifact guard warns from the index alone
        "bytes": _artifact_bytes(cfg, name, done),
    }
    index_entry["build_memo_key"] = prep.get("memo_key")
    if isinstance(prep.get("ref_origin"), dict):
        index_entry["ref_origin"] = prep["ref_origin"]
    from ..launch.records import index_row
    previous = index_row(cfg.data_dir, name) or {}
    for key in ("variant", "base", "description"):
        if key in previous:
            index_entry[key] = previous[key]
    index_entry.update(freshness_fields(cfg, prep))
    if isinstance(prep.get("source_sha256"), str):
        # /api/subjects compares it with a tracked demo's file
        index_entry["source_sha256"] = prep["source_sha256"]
    return index_entry


def _artifact_bytes(cfg: _OpConfig, name: str, done: _Committed) -> Optional[int]:
    """The JSON size of the artifact this build leaves current."""
    if done.art_blob is not None:
        return len(done.art_blob)
    from .. import items
    try:       # an unchanged replay wrote nothing: its version's payload names its decoded size
        return items.payload_claimed_size(versions.artifact_path(cfg.data_dir, name))
    except (OSError, ValueError):
        return None


def _snapshot(cfg: _OpConfig, prep: dict, done: _Committed, index_entry: dict,
              memo_version: Optional[dict]):
    """Save this build as an immutable version and point the kernel's aliases at it ->
    ``(version, why it failed or None, the version it replaced or None)``. Comparisons resolve to
    the frozen id, so a later recompile cannot rewrite what an older A/B result meant."""
    target, art, name = done.target, done.art, prep["name"]
    if done.unchanged:
        # the proven descriptor is the snapshot; re-recording would rewrite the same aliases
        return copy.deepcopy(memo_version), None, None
    origin = origin_block(cfg, name)
    version = version_warning = None
    try:
        with stages.span("persist:snapshot"):
            version = versions.snapshot_version(
                cfg.data_dir, art, artifact_file=target.fname, label=name,
                index_entry=index_entry,
                cubin_path=(target.dest if target.has_cubin else None),
                art_canonical=done.art_blob, art_sha256=done.art_sha,
                build=buildmemo.build_block(prep["memo_key"], None, prep.get("defines"),
                                            list(prep.get("include_dirs") or [])
                                            if prep.get("tree_form") else None,
                                            split=buildmemo.split_record(prep.get("build_kw")),
                                            beside=prep.get("_beside"),
                                            beside_unknown=prep.get("_beside_unknown"),
                                            compiler=prep.get("compiler_record"),
                                            # from the artifact, never the request: a
                                            # replay of an "off" build may be asked as "full"
                                            verify_mode=_lm.build_mode(art),
                                            # the rule the picker row reads (_index_entry)
                                            verbatim=_lm.is_verbatim(art),
                                            quick=bool(art.get("quick")),
                                            shed_from=prep.get("shed_from")),
                origin=origin, tree=prep.get("posted_tree"),
                # the bytes are exactly these (proven above), so landing on the version the alias
                # already names skips the catalog write
                reuse_proven=True,
                # a new version writes and empties it (_catalog_and_reply)
                picker_row=index_entry)
    except Exception as e:
        # without an item store the compile transaction committed <name>.json, so this is only the
        # catalog's degradation; with one, the caller fails the build
        version_warning = f"immutable version snapshot failed: {type(e).__name__}: {e}"
    if version:
        # warm the byte-identity proofs for the next no-change replay
        hashes = version.get("hashes") or {}
        if hashes.get("artifact_sha256") and target.plain:
            versions.record_proof(target.out_path, hashes["artifact_sha256"])
        if target.has_cubin and hashes.get("cubin_sha256"):
            versions.record_proof(target.dest, hashes["cubin_sha256"])
    return version, version_warning, (origin or {}).get("parent_version_id")


def _patched_next(prep: dict, art: dict) -> bool:
    """Whether this is a build's own reply, not an upgrade's, whose source holds inline SASS blocks,
    counted as webui/liveinline.js inlineSassBlocks counts them."""
    summary = art.get("inline_sass")
    blocks = summary.get("blocks") if isinstance(summary, dict) else None
    return prep.get("_upgrade_token") is None and isinstance(blocks, int) and blocks > 0


def _catalog_and_reply(cfg: _OpConfig, prep: dict, done: _Committed, elapsed_ms: int,
                       index_entry: dict, version: Optional[dict],
                       version_warning: Optional[str], prev_version_id: Optional[str]) -> Reply:
    """Merge the index row, then build the reply."""
    # The page patches a build with inline SASS blocks the moment its reply lands (liveinline.js
    # patchAhead), and refreshIndex (app.js) fetches the index view for a reply without the catalog,
    # so such a reply leaves it out and the page reads it while the patch runs. Rendering the view here
    # reads the whole picker before the reply can leave: about 20 ms of each armed press with 416
    # kernels, measured when it also took every kernel's family. An upgrade keeps its
    # catalog, because a verify the person asks for refreshes the picker only from the catalog its
    # upgrade carries (livearmed.js).
    with_catalog = bool(prep.get("inline_artifact")) and not _patched_next(prep, done.art)
    with stages.span("persist:index"):
        merged_index = put_picker_row_for_reply(cfg.data_dir, index_entry, with_catalog)
    return _finish(cfg, prep, done, elapsed_ms, merged_index, version=version,
                   version_warning=version_warning, prev_version_id=prev_version_id)


def _finish(cfg: _OpConfig, prep: dict, done: _Committed, elapsed_ms: int, merged_index,
            *, version, version_warning, prev_version_id) -> Reply:
    """The memo record, the fast gate's marks, then the one reply every path assembles."""
    target, art, name = done.target, done.art, prep["name"]
    memo_state, memo_skip_why = _record_memo(cfg, prep, target.fname, version, done.unchanged)
    with stages.span("persist:runs"):
        voided = _voided_actions(cfg, prep, target.cubin_rel)
        stored_runs = _settle_phase_a_runs(cfg, prep, art, target.cubin_rel, version)
        phase_a_outcome = _phase_a_outcome(prep, art)
    with stages.span("persist:panes_compare"):
        early_view = prep.pop("_parts_art", None)
        panes_same, compared_view = _panes_verdict(early_view, art, prep.pop("_preview_published", False))
        asked_held = panes_same is True and prep.get("panes_if_changed") is True
        held_view = _first_view(early_view, prep.pop("_partial_art", None)) if asked_held else None
    with stages.span("persist:kernels"):
        kernels = _kernel_rows(os.path.join(cfg.workdir, target.cubin_rel) if target.cubin_rel else None,
                               art, cfg.data_dir, (version or {}).get("id"),
                               # an unchanged replay replaced nothing: no diff
                               None if done.unchanged else prev_version_id, kernel=name)
    cubin_sha = (sha256_bytes(done.new_cubin_bytes) if done.new_cubin_bytes is not None
                 else (done.proven_cubin_sha if done.unchanged else None))
    eq = art.get("equivalence") or {}
    fm_note = launch_spec.fast_math_note(prep.get("nvcc_flags"), prep.get("nvcc_from", "default"))
    reply = {
        "ok": True, "stage": "done", "artifact": target.fname, "name": name,
        "arch": prep["arch"], "elapsed_ms": elapsed_ms,
        **kernels,
        "verify_mode": prep.get("verify_mode", "full"),
        **({"shed": prep["shed"]} if prep.get("shed") else {}),
        "memo": memo_state,
        **({"memo_skip_why": memo_skip_why} if memo_skip_why else {}),
        # the flags the build compiled with (a memo hit: its key's) and their layer
        "nvcc_flags": prep.get("nvcc_flags"),
        "math": launch_spec.math_record(prep.get("nvcc_flags")),
        "compiler": prep.get("compiler_record"),
        **({"defines": prep.get("defines")} if prep.get("defines") is not None else {}),
        # each define's layer, when a plan gave one (docs/PLAN_DEFINES.md)
        **({"define_sources": prep["define_sources"]} if prep.get("define_sources") else {}),
        # fast math, said in words, with the way to turn it off
        **({"nvcc_note": fm_note} if fm_note else {}),
        "unroll_mode": (prep.get("unroll1") or {}).get("mode"),
        # the kernelscope: comments the build read, and whether each applied (the mode wins)
        **({"unroll_source": [{k: e.get(k) for k in ("function", "file", "line", "mode", "applied")}
                              for e in (prep.get("unroll1") or {}).get("source")]}
           if (prep.get("unroll1") or {}).get("source") else {}),
        "launch_from": {"nvcc_flags": prep.get("nvcc_from", "default"),
                        "defines": prep.get("defines_from", "default")},
        "verified": art.get("verified"),
        "identical": eq.get("identical"),
        # verify "off" built and kept the unproven line-split rewrite, not nvcc's compile
        **({"split_unproven": {"why": _lm.SPLIT_UNPROVEN}} if _lm.is_split_unproven(art) else {}),
        # no split matched, so the source as written is served, not the split
        **({"split_differs": {"why": _lm.split_differs(art)}}
           if (art.get("split_search") or {}).get("state") == "searching" else {}),
        # actions the fast gate ran ahead of a proof that then failed: void
        **({"voided_actions": voided} if voided else {}),
        # the phase-A runs of this build whose records this commit stored
        **({"stored_runs": stored_runs} if stored_runs else {}),
        # the verdict over this build's phase-A runs and captures (serve/phase_a_runs.py): "verified" files them
        # under this version even when storing one failed, "proof_failed" files none
        **({"phase_a_outcome": phase_a_outcome} if phase_a_outcome else {}),
        **({"verdict_unrecorded": True} if prep.get("_verdict_unrecorded") else {}),
        **({"panes_unchanged": panes_same} if panes_same is not None else {}),
        **({"panes_unchanged_view": compared_view} if compared_view else {}),
        # what verified/identical claim about: "all", or the symbols compared
        "verify_scope": art.get("verify_scope", "all"),
        "parse_mode": art.get("parse_mode"),
        "stmts_transformed": art.get("stmts_transformed"),
        "notes": art.get("notes", []),
        "source_path": prep["src_path"],
        # the edit ops' target; None = no cubin, and editing refuses
        "cubin": target.cubin_rel,
        # the client's stamp guard pairs build and patch without a /api/versions round trip
        **({"cubin_sha256": cubin_sha} if cubin_sha else {}),
        "patches_invalidated": done.patches_invalidated,
        **({"inline_sass_store_sha256": prep["_inline_store_sha256"]}
           if prep.get("_inline_store_sha256") else {}),
        "version_id": version.get("id") if version else None,
        # The version row inline (versions.snapshot_version's default aliases), so the client need
        # not re-read the 3 MB vindex.json after every build.
        **({"version_row": {
                "desc": version,
                "aliases": {target.fname: version["id"],
                            "current:" + name: version["id"]}}}
           if version and version.get("id") else {}),
        **({"version_warning": version_warning} if version_warning else {}),
        **({"inline_sass": art["inline_sass"]} if isinstance(art.get("inline_sass"), dict) else {}),
        **({"body_only": True} if done.body_only else {}),
        **({"body_only_why": done.body_only_why} if done.body_only_why else {}),
        **({"inline_sass_store_warning": done.store_warning} if done.store_warning else {}),
        # opt-in: the bytes the client would re-GET, so two round trips collapse into this one
        **({**(_inline_slice(cfg, target.fname, art, prep["inline_slice"], held=held_view)
               if prep.get("inline_slice") else _inline_artifact(art, asked_held)),
            "index": merged_index} if prep.get("inline_artifact") else {}),
        **prep["extra"],                 # multi-file form: files: [...], main: "..."
    }
    with stages.span("persist:publish"):
        publish_build(prep, reply, target.fname, memo_state, (version or {}).get("id"),
                      os.path.join(cfg.workdir, target.cubin_rel) if target.cubin_rel else None)
    return 200, reply


def _record_memo(cfg: _OpConfig, prep: dict, fname: str, version, unchanged: bool):
    """Memoize only what the version store can serve back, and only when the key covers the inputs
    -> ``(memo state, why it is off)``."""
    memo_state = prep.get("memo_state", "off")
    memo_skip_why = prep.get("memo_skip_why") or ""
    if not (prep.get("memo_ok") and version and version.get("id")):
        return memo_state, memo_skip_why
    record = dict(version_id=version["id"], artifact_file=fname,
                  name=prep["name"], sources_fp=prep.get("sources_fp"))
    # the kernel's own work directory, which _target proved safe
    memo_dir = buildmemo.kernel_dir(cfg.workdir, prep["name"])
    if unchanged:
        # re-record only so the LRU sees the use: a hot entry must not age out under keystrokes
        with stages.span("persist:memo"):
            buildmemo.record(memo_dir, prep["memo_key"], **record)
        return memo_state, memo_skip_why
    # The inputs were hashed before the compile (or before phase A, minutes ago): a header edited
    # since, or a file that took an include over, means the key does not name these bytes, and
    # recording it would poison the key permanently.
    root = prep.get("deps_root") or ""
    with stages.span("persist:memo"):
        moved = (buildmemo.inputs_moved(prep.get("deps"), root)
                 or buildmemo.shadow_moved(prep.get("deps_shadow"), root))
    if moved:
        return "off", moved
    # the key names the compiler it was taken with, and the build's own notes say which ones
    # ran; a replay compiled nothing, and the entry it replays passed this check when recorded
    wrong = (None if memo_state == "hit"
             else nvrtc_path.memo_mismatch(prep.get("memo_compiler"), prep["src_path"]))
    if wrong:
        return "off", wrong
    with stages.span("persist:memo"):
        buildmemo.record(memo_dir, prep["memo_key"], **record)
        # Only a scan that ran refreshes the sidecar: a reused one re-proved the record it would
        # rewrite. Without the scan's raw dep paths nothing is recorded.
        if not prep.get("deps_reused"):
            raw = raw_dep_paths(prep.get("deps_hint"))
            buildmemo.record_scan(
                memo_dir, prep.get("sources_fp") or "",
                shadow=prep.get("deps_shadow"),
                rows=prep.get("deps"),
                root=root,
                includes=(prep.get("build_kw") or {}).get("includes"),
                arch=prep["arch"],
                nvcc_flags=prep.get("scan_nvcc_flags", prep.get("nvcc_flags")),
                opt_ptxas="-O3",
                include_dirs=prep.get("include_dirs"),
                tree_form=bool(prep.get("tree_form")),
                raw_paths=list(raw) if isinstance(raw, (list, tuple)) else None,
                # request-controlled (the serve materializes sources here): not a guard
                owned_dirs=[root])
    return memo_state, memo_skip_why


def _voided_actions(cfg: _OpConfig, prep: dict, cubin_rel: Optional[str]) -> list:
    """Resolve the fast gate's marks, last, so nothing fallible before can eat the voided list.

    An early run stands when the program it ran is the one persisted (serve/early_run.py): only a
    final cubin with a different code image voids it, compared here, never assumed.

    A build of the source as written (verify "off" or "quick") proves nothing and so voids nothing:
    its early actions ran the phase-A cubin, the very compile it saves (verify.py's verbatim branch),
    so its collect resolves their marks as kept. Left unresolved, they would fill the window until it
    refuses every early run of the kernel (phased._ACTIONS_CAP).
    """
    if "_proof_ok" not in prep:
        if prep.get("verify_mode") in NO_PROOF_MODES and prep.get("_upgrade_token"):
            phased.resolve_actions(cfg.workdir, prep["name"], prep["_upgrade_token"], True)
        return []
    voided = phased.resolve_actions(cfg.workdir, prep["name"], prep.get("_upgrade_token"), prep["_proof_ok"])
    if not (voided and cubin_rel):
        return voided
    try:
        from .. import sassflow
        persisted = sassflow._nondebug_sha(os.path.join(cfg.workdir, cubin_rel))
    except Exception:
        persisted = None
    return [a for a in voided
            if not (a.get("original") and a.get("code_sha") and persisted is not None
                    and a.get("code_sha") == persisted)]


def _settle_phase_a_runs(cfg: _OpConfig, prep: dict, art: dict, cubin_rel: Optional[str],
                         version) -> list:
    """Store the phase-A runs held for this build when its proof passed, with the version id this
    commit made, and retire the rest (serve/phase_a_runs.py) -> the run ids stored. A commit with
    no upgrade token retires the runs of the builds it replaced. Advisory: never fails the build."""
    token = prep.get("_upgrade_token")
    outcome = _phase_a_outcome(prep, art)
    try:
        got = phase_a_runs.settle(
            cfg, prep["name"], token, outcome, version_id=(version or {}).get("id"),
            cubin_path=os.path.join(cfg.workdir, cubin_rel) if cubin_rel else None)
    except Exception:
        return []
    return got.get("stored") or []


def _phase_a_outcome(prep: dict, art: dict) -> Optional[str]:
    """This commit's verdict over its build's phase-A runs (serve/phase_a_runs.py), or None for a
    commit with no upgrade token."""
    if not prep.get("_upgrade_token"):
        return None
    if "_proof_ok" in prep:
        proof_ok = prep["_proof_ok"]
    else:
        # an obsolete generation records no verdict window entry, but its proof still ran
        proof_ok = bool(art.get("verified")) and isinstance(art.get("equivalence"), dict)
    return phase_a_runs.VERIFIED if proof_ok else phase_a_runs.PROOF_FAILED


# the keys whose equality lets the client adopt the verdict in place (webui/liveedit.js)
_PANE_KEYS = ("functions", "files", "parts", "orig_source", "split_source", "ptx_source",
              "library_files", "library_files_index", "kernel", "arch")


def _inline_artifact(art: dict, held: bool) -> dict:
    """The reply's ``artifact_json``. ``held``: the caller holds this build's whole parts view
    (``panes_if_changed``) and the panes equal it, so the reply leaves them out and names them
    (``artifact_json_omits``), with every key in its order (``artifact_keys``). A megakernel's
    panes are 50 MB, which the page parsed again right after the parts view it already showed."""
    if not held:
        return {"artifact_json": art}
    return {"artifact_json": {k: v for k, v in art.items() if k not in _PANE_KEYS},
            "artifact_json_omits": [k for k in _PANE_KEYS if k in art], "artifact_keys": list(art)}


def _inline_slice(cfg: _OpConfig, fname: str, art: dict, spec: dict, key: str = "artifact_slice",
                  sorted_file: bool = True, held: Optional[dict] = None) -> dict:
    """The reply's ``artifact_slice`` (``inline_slice``; phase A's ``fast_slice`` of the fast view):
    what GET /api/artifact_slice answers for that function and those sections, cut from the object
    this build just wrote to ``fname``, its version named by the file's stat. A client that shows
    one function never reads the rest of it (50 MB on a megakernel). The content is GET's; key order
    below the function list is the build's own, as ``artifact_json``'s always was. A cut that
    cannot be made says why, and the client reads the slice itself. ``held``: the view of this build
    that the caller's slice came from, equal to ``art`` (``_without_held``)."""
    secs = spec.get("sections")
    fns = art.get("functions")
    # the artifact is written with sorted keys (_canonical), so a GET lists its functions sorted
    doc = (dict(art, functions=dict(sorted(fns.items()))) if sorted_file and isinstance(fns, dict)
           else art)
    try:
        code, sl = artifact_slice.slice_payload(cfg.data_dir, fname, spec["function"],
                                                None if secs is None else ",".join(secs),
                                                workdir=cfg.workdir, doc=doc)
    except Exception as e:
        code, sl = 500, {"error": f"{type(e).__name__}: {e}"}
    if code == 200:
        return _without_held(sl, held, key) if held else {key: sl}
    why = sl.get("code") or ("unknown_function" if code == 404 and "functions" in sl else "slice_failed")
    return {key + "_error": {"code": why, "error": sl.get("error"),
                             **({"functions": sl["functions"]} if "functions" in sl else {})}}


def _without_held(sl: dict, held: dict, key: str) -> dict:
    """The slice less what the caller holds from ``held`` (``panes_if_changed``), named in
    ``<key>_omits``: the top-level ``keys``, and the ``row`` keys of the one function. What that view
    lacked still comes. A megakernel's function was 63 MB, which the page parsed and threw away."""
    fn, row = next(iter(sl["functions"].items()))
    seen = (held.get("functions") or {}).get(fn)
    if not (isinstance(row, dict) and isinstance(seen, dict)):
        return {key: sl}
    keys = [k for k in _PANE_KEYS if k != "functions" and k in sl and k in held]
    kept = {k: v for k, v in sl.items() if k not in keys}
    kept["functions"] = {fn: {k: v for k, v in row.items() if k not in seen}}
    return {key: kept, key + "_omits": {"keys": keys, "row": [k for k in row if k in seen]}}


def _first_view(whole: dict, partial: Optional[dict]) -> Optional[dict]:
    """The narrowest view of this build the page may hold a slice of: ``partial``, the view of the
    shown function alone, when one came first, else ``whole``, which the caller proved equal to the
    verified artifact. None when ``partial`` says anything else than ``whole``, because only the
    whole view was compared. They share most values, and ``==`` passes over a shared one at once."""
    if partial is None:
        return whole
    rows, full = partial.get("functions"), whole.get("functions")
    if not (isinstance(rows, dict) and isinstance(full, dict)):
        return None
    same = (all(partial[k] == whole.get(k) for k in _PANE_KEYS if k != "functions" and k in partial)
            and all(isinstance(row, dict) and isinstance(full.get(fn), dict)
                    and all(v == full[fn].get(k) for k, v in row.items()) for fn, row in rows.items()))
    return partial if same else None


def _panes_verdict(early_view, art: dict, preview_published: bool) -> Tuple[Optional[bool], Optional[str]]:
    """The reply's ``panes_unchanged`` and ``panes_unchanged_view``: whether the panes equal the early
    parts view, and that view's id, which the page must be showing to adopt the verdict in place
    (webui/app.js adoptVerdict). A build that published NVRTC's preview claims neither: a page that
    predates the view id (a tab left open across a deploy) adopted the verdict over whatever parts
    view it held, the preview's rows too, so such a build sends the panes whole and every page
    replaces its rows."""
    if preview_published:
        return None, None
    same = _panes_unchanged(early_view, art)
    return same, (early_view.get("view_id") if same is True else None)


def _panes_unchanged(early_view, art: dict) -> Optional[bool]:
    """Did the panes change from the early parts view? None when there was none to compare, and
    for a view of one function or NVRTC's preview, which are not what the artifact is compared with.

    The panes are compared as Python values, in C. On JSON data that is the comparison of their
    sorted JSON text, except that 1 and 1.0, which the page parses to the same number, compare
    equal, a True compares equal to a 1, which no pane field holds in one build and not in the
    other, since both views come from the same row and flow writers, and a NaN compares unequal
    (a changed answer, which costs the page only a read). Serializing both sides took 1.7 s on
    the live megakernel and 3.9 s on a loaded box, and this takes 0.3 s."""
    if not isinstance(early_view, dict) or "partial" in early_view or early_view.get("preview"):
        return None
    try:
        return all(early_view.get(k) == art.get(k) for k in _PANE_KEYS)
    except Exception:
        return None


KERNEL_ROWS_MAX = 64  # a big translation unit has dozens


def _kernel_rows(cubin_path: Optional[str], art: dict, data_dir: str, version_id: Optional[str],
                 prev_version_id: Optional[str], *, kernel: str) -> dict:
    """The build reply's ``kernels`` rows (short name, cuobjdump resources, localmem) and ``vs_previous``.

    Advisory: a failure is a note, never a failed build.
    """
    syms = sorted(s for s in (art.get("functions") or {}) if isinstance(s, str))
    if not syms:
        return {}
    try:
        from ..entries import short_names
        short = short_names(syms, only=syms[:KERNEL_ROWS_MAX])
    except Exception:
        short = {s: s for s in syms}
    res, why = (nvtools.resource_usage(cubin_path) if cubin_path
                and os.path.isfile(cubin_path) else (None, "no cubin was persisted"))
    rows = [{"function": short.get(s, s), "symbol": s, **((res or {}).get(s) or {})}
            for s in syms[:KERNEL_ROWS_MAX]]
    out = {"kernels": rows}
    if len(syms) > KERNEL_ROWS_MAX:
        out["kernels_more"] = len(syms) - KERNEL_ROWS_MAX
    if why:
        out["kernels_note"] = f"no resource numbers: {why}"
    out.update(_census_fields(rows, art))
    out.update(_local_mem_fields(rows, art, cubin_path, res, short, data_dir=data_dir, version_id=version_id,
                                 prev_version_id=prev_version_id, res_why=why, kernel=kernel))
    return out


# The census an agent used to take from nvdisasm | grep | wc: instructions and opcodes per kernel.
CENSUS_KERNELS = 8      # kernels whose row carries an opcodes line, the most instructions first
OPCODES_TOP = 12        # mnemonics on one opcodes line, the most frequent first
OPCODES_CHARS = 200     # and at most this many characters of them, so the line stays one line


def opcodes_line(ops: dict) -> str:
    """``opcode_counts`` as one short line: the most frequent mnemonics with their rows, then how
    many were left out and the call that lists them all, e.g.
    ``FFMA 32 · LDG.E.128 4 · EXIT 1 (+9 more: sass_range {name, function, opcodes: true})``."""
    parts, size = [], 0
    for op, n in ops.items():
        part = f"{op} {n}"
        if parts and (len(parts) == OPCODES_TOP or size + len(part) > OPCODES_CHARS):
            break
        parts.append(part)
        size += len(part) + 3
    line = " · ".join(parts)
    more = len(ops) - len(parts)
    if more:
        line += f" (+{more} more: sass_range {{name, function, opcodes: true}})"
    return line


def _census_fields(rows: list, art: dict) -> dict:
    """Give each row its ``insns`` and, for the CENSUS_KERNELS kernels with the most, its
    ``opcodes`` line, counted as ``sass_range {opcodes: true}`` counts the same build's listing
    (``sassrange.census``). Returns a note when kernels went without opcodes. Never raises."""
    got: dict = {}
    try:
        with stages.span("persist:census"):
            fns = art.get("functions") or {}
            for r in rows:
                F = fns.get(r["symbol"])
                c = sassrange.census(F.get("split_insns"), F.get("flow")) if isinstance(F, dict) else None
                if c is not None:
                    got[r["symbol"]] = c
    except Exception as e:
        return {"census_note": f"no instruction census: {type(e).__name__}: {e}"}
    biggest = set(sorted(got, key=lambda s: (-got[s]["insns"], s))[:CENSUS_KERNELS])
    for r in rows:
        c = got.get(r["symbol"])
        if c is None:
            continue
        r["insns"] = c["insns"]
        if r["symbol"] in biggest:
            r["opcodes"] = opcodes_line(c["opcodes"])
    if len(got) > CENSUS_KERNELS:
        return {"census_note": f"opcodes for the {CENSUS_KERNELS} of {len(got)} kernels with the most "
                               "instructions; sass_range {name, function, opcodes: true} counts any other"}
    return {}


def _local_mem_fields(rows: list, art: dict, cubin_path: Optional[str],
                      res: Optional[dict], short: dict, *,
                      data_dir: Optional[str], version_id: Optional[str],
                      prev_version_id: Optional[str],
                      res_why: Optional[str] = None, kernel: Optional[str] = None) -> dict:
    """Fill each row's ``reg_cap``/``local_mem``; return ``vs_previous`` and notes. Never raises.

    A summary with unknown resource numbers (``res_why``) is not kept for the next build.
    """
    extra: dict = {}
    try:
        with stages.span("persist:local_mem"):
            summary = localmem.summarize(art, cubin_path, res or {})
            fields = localmem.row_fields(summary, [r["symbol"] for r in rows])
        for r in rows:
            r.update(fields.get(r["symbol"]) or {})
    except Exception as e:
        return {"local_mem_note": f"no local-memory numbers: {type(e).__name__}: {e}"}
    if not res_why:
        localmem.remember(version_id, summary)
    if not (data_dir and prev_version_id and version_id and prev_version_id != version_id):
        return extra
    try:
        with stages.span("persist:vs_previous"):
            prev, why = localmem.version_summary(data_dir, prev_version_id, kernel=kernel)
            if prev is None:
                return {"vs_previous_note": f"{why}; sass_diff {{a: "
                        f"\"{prev_version_id}\", b: \"{version_id}\"}} compares them"}
            changed = localmem.compare(prev, summary, short)
            unknown = [w for w in (why, res_why and f"this build's resource numbers: {res_why}") if w]
            if unknown:
                # LDL/STL still compare; registers and frame could not
                extra["vs_previous_note"] = ("registers and frame not compared: " + "; ".join(unknown))
    except Exception as e:
        return {"vs_previous_note": f"no comparison: {type(e).__name__}: {e}"}
    if changed:
        extra["vs_previous"] = {"version": prev_version_id, "kernels": changed[:localmem.DIFF_KERNELS]}
        if len(changed) > localmem.DIFF_KERNELS:
            extra["vs_previous"]["kernels_more"] = len(changed) - localmem.DIFF_KERNELS
    return extra
