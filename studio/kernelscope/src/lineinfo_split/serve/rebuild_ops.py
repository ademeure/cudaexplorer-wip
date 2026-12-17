"""Rebuild selected items through the ordinary scratch and project build operations.

The dispatch holds their existing lanes. A batch occupies one build slot, runs in
order, stops at the first failure, and never invokes a measurement operation.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Optional

from .. import posted_tree, stages, versions
from ..launch.records import index_row, recorded_build
from ..names import is_twin, kernel_of, twin_name
from . import demo_state, recompile
from .op_schema_keys import NO_PROOF_MODES
from .look_measure import kept_verify, stored_verify
from .validate import _NAME_RE, refuse

REBUILD_KEYS = frozenset({"items", "original", "verify"})
MAX_ITEMS = 128


def items_error(body):
    items = body.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        return "Choose between 1 and 128 items to rebuild."
    for item in items:
        if not isinstance(item, dict) or set(item) - {"name", "version_id"}:
            return "Each item needs a name and may name its current version."
        n = item.get("name")
        if not isinstance(n, str) or not n or len(n) > 128 or _NAME_RE.search(n):
            return "An item has an invalid name."
        v = item.get("version_id")
        if v is not None:
            import re
            if not isinstance(v, str) or not re.fullmatch(r"v_[0-9a-f]{24}", v):
                return "An item has an invalid version."
    # "update" was the page's word for a plain rebuild until 10-28; a tab or an agent from before still sends it
    if body.get("original") not in (None, "update", "restore"):
        return "Leave out original to rebuild the current source, or set it to restore."
    from .op_schema_keys import VERIFY_MODES
    if body.get("verify") is not None and body["verify"] not in VERIFY_MODES:
        return ("Set verify to one of " + ", ".join(VERIFY_MODES)
                + ", or leave it out to rebuild each item in its own mode.")
    return None


def lane_keys(body, data_dir):
    if items_error(body):
        return ["@rebuild"]
    from .project2_store import artifact_project_of
    keys = set()
    for item in body["items"]:
        name = item["name"]
        parent = kernel_of(name)
        for n in (name, parent, twin_name(parent)):
            prov = artifact_project_of(SimpleNamespace(data_dir=data_dir), n)
            keys.add("project:" + prov[0] + "::" + n if prov else "artifact:" + n)
    return sorted(keys)


def _saved_tree(cfg, name):
    """A files kernel's saved text: ``{files, main, include_dirs}`` its last attempt posted
    (lineinfo_split/posted_tree.py), with the work tree's own text for each file someone changed on
    disk since that attempt wrote it, never the inline-SASS pre-pass's marked text or its twin
   . None when no attempt recorded one (a build from before posted trees, which reads the
    work tree as it did), False when a changed file cannot be read."""
    from . import tree_record
    saved = posted_tree.saved(cfg.workdir, name)
    if saved is None:
        return None
    files, written = dict(saved["files"]), saved.get("written") or {}
    tree = os.path.realpath(os.path.join(cfg.workdir, name, "tree"))
    if not tree.startswith(os.path.realpath(cfg.workdir) + os.sep + name + os.sep):
        return False
    try:
        live = tree_record.digest(tree) if os.path.isdir(tree) else {}
        for rel in sorted(set(live) | set(written)):
            if live.get(rel) == written.get(rel):
                continue                                # as the attempt left it
            if rel not in live:
                files.pop(rel, None)                    # removed on disk
                continue
            path = os.path.realpath(os.path.join(tree, rel))
            if not path.startswith(tree + os.sep) or live[rel].startswith("symlink:"):
                return False
            with open(path, encoding="utf-8") as f:
                files[rel] = f.read()
    except (OSError, UnicodeError):
        return False
    if saved["main"] not in files:
        return False
    return {"files": files, "main": saved["main"], "include_dirs": saved["include_dirs"]}


def _source_body(cfg, name, row, original):
    from .staleness import working_source
    art = demo_state.artifact(cfg.data_dir, name, limit=None)
    from . import tree_record
    ship = demo_state.shipped_sources().get(name)
    # A tree build's text is its tree, rebuilt below like any tree; the loose <name>.cu an earlier single-file build
    # left beside it is not the person's saved text (tree_record.built_as_tree), so it is never built or kept.
    if ship and (original == "restore" or not tree_record.built_as_tree(cfg.workdir, name)):
        # Restore builds today's shipped text, so the copy no longer differs (_one keeps unbuilt saved text first).
        # A rebuild keeps the person's text, saved edits included, and never takes a newer shipped one.
        work = working_source(cfg, name)
        now = {row.get("working_source_sha256"), row.get("source_sha256"),
               demo_state.source_sha256(art["orig_source"]) if isinstance(art.get("orig_source"), str) else None}
        unbuilt = work is not None and demo_state.source_sha256(work) not in now
        source = (ship["source"] if original == "restore" else
                  work if unbuilt else art.get("orig_source") or ship["source"])
        body = {"name": name, "source": source}
    else:
        files = {f["path"]: f["orig_source"] for f in art.get("files", [])
                 if isinstance(f, dict) and isinstance(f.get("path"), str)
                 and isinstance(f.get("orig_source"), str)}
        saved = _saved_tree(cfg, name) if tree_record.built_as_tree(cfg.workdir, name) else None
        if saved is False:
            return None
        if saved is not None:
            body = dict(saved, name=name)
        elif tree_record.built_as_tree(cfg.workdir, name):
            main = next(iter(files), None)
            record = tree_record.read(cfg.workdir, name)
            tree = os.path.realpath(os.path.join(cfg.workdir, name, "tree"))
            if not tree.startswith(os.path.realpath(cfg.workdir) + os.sep + name + os.sep):
                return None
            try:
                live = tree_record.digest(tree)
                # The compiler artifact omits unused saved files; rebuilding still keeps that text.
                for rel in set(files) | set(live):
                    if rel not in live:
                        files.pop(rel, None)
                    elif rel not in files or live[rel] != record["files"].get(rel):
                        path = os.path.realpath(os.path.join(tree, rel))
                        if not path.startswith(tree + os.sep) or live[rel].startswith("symlink:"):
                            return None
                        with open(path, encoding="utf-8") as f:
                            files[rel] = f.read()
            except (OSError, UnicodeError):
                return None
            if not main or main not in files:
                return None
            body = {"name": name, "files": files, "main": main}
        elif len(files) > 1:
            body = {"name": name, "files": files, "main": next(iter(files))}
        elif isinstance(art.get("orig_source"), str):
            body = {"name": name, "source": working_source(cfg, name) or art["orig_source"]}
        else:
            return None
    build = recorded_build(cfg.data_dir, name)
    if "files" in body:
        body.setdefault("include_dirs", build.get("include_dirs", ["."]))
    if "split" in build:
        body["split"] = build["split"]
    recipe = row.get("build_request") or {}
    from . import launch_spec
    current = launch_spec.build_view(launch_spec.load_store(cfg.workdir, name))
    previous = recipe.get("settings", current)
    # each name's layer is in the build request only (a version dedupes by content, so its build block
    # cannot say which layer gave a name); a recipe without layers took no name from a plan
    defines = (recorded_defines(cfg, name, recipe["defines"], recipe.get("define_sources"))
               if "defines" in recipe else recorded_defines(cfg, name, build.get("defines")))
    if defines is not None:
        body["defines"] = defines
    for key in ("nvcc_flags", "lineinfo_mode", "lineinfo_files"):
        if key in recipe:
            if key == "nvcc_flags" and any(previous.get(k) != current.get(k) for k in ("nvcc_policy", "extra_flags")):
                continue
            body[key] = recipe[key]
    if "nvcc_flags" not in recipe and not ship:
        # Older descriptors carried effective flags in their artifact, including -D
        # tokens. Defines have their own validated channel on recompile.
        flags = list(art.get("nvcc_flags") or [])
        if flags:
            body["nvcc_flags"] = [f for f in flags if not f.startswith("-D")]
    # the mode its current build was asked for (look_measure.kept_verify), unless the request names one (_one);
    # a kernel with no build that says takes the serve's default
    mode = kept_verify(cfg.data_dir, name)
    if mode is not None:
        body["verify"] = mode
    # Match project builds: the install's chosen GPU, rather than the old artifact's arch. A starting kernel with
    # an arch of its own compiles for no other.
    from ..starting_kernels import own_arch
    if own := own_arch(name, row.get("arch")):
        body["arch"] = own
    elif cfg.gpu_type and not getattr(cfg, "compile_only", None):
        body["gpu_type"] = cfg.gpu_type
    else:
        body["arch"] = getattr(cfg, "compile_only", None) or cfg.arch
    return body


def recorded_defines(cfg, name, tokens, sources=None) -> Optional[dict]:
    """The defines a rebuild of a version built with ``tokens`` sends: those, while the kernel's
    saved build settings name the defines its latest build recorded, else None, so that a changed
    launch spec wins. The rebuild op, files-map edits and a source-less propose_version share it.

    A name ``sources`` says a plan or an in-file #plan block gave is left out: the rebuild reads the
    plans and the source again, so a plan whose defines changed since wins as a changed launch spec
    does (docs/PLAN_DEFINES.md)."""
    from . import launch_spec
    from ..plan_defines import PLAN_SOURCES, token_pairs
    if isinstance(sources, dict) and isinstance(tokens, list):
        tokens = [t for t in tokens if sources.get(t.partition("=")[0]) not in PLAN_SOURCES]
    if not (isinstance(tokens, list) and tokens and all(isinstance(t, str) for t in tokens)):
        return None
    recipe = (index_row(cfg.data_dir, name) or {}).get("build_request") or {}
    current = launch_spec.build_view(launch_spec.load_store(cfg.workdir, name))
    if recipe.get("settings", current).get("defines") != current.get("defines"):
        return None
    return token_pairs(tokens)


def _working(cfg, name):
    """The state the page stands on for ``name``: its build, or the build's active SASS patch."""
    from ..patch_stack import PatchesCorrupt, working_state
    from . import patches
    try:
        return working_state(cfg.data_dir, cfg.workdir, name, patches._load_patches)["state"]
    except PatchesCorrupt:
        return versions.alias_version_id(cfg.data_dir, name + ".json")


def _draft(cfg, name, files, state, moving=None):
    """Keep each saved file set separately, so a second restore never replaces earlier unbuilt edits."""
    from . import drafts
    text = files[""] if set(files) == {""} else json.dumps(files, sort_keys=True)
    tab = "restore-" + demo_state.source_sha256(text)[:16]
    code, reply = drafts.save(cfg.data_dir, cfg.actor, {"name": name, "base_state": state, "editor": "source",
                                                       "files": files, "tab": tab}, workdir=cfg.workdir)
    if not reply.get("ok"):
        return moving if moving else (code, reply)
    if moving and moving["id"] != reply["id"]:
        drafts.drop(cfg.data_dir, cfg.actor, {"id": moving["id"]})
    return {"id": reply["id"], "state": state, "files": files}


def _keep_unbuilt(cfg, name, row):
    """Keep saved edits from either source form before Restore changes the working build.

    The last successful build can use the other form than a failed attempt, so its
    record cannot decide which saved files need protection. Keep both when necessary.
    """
    from . import tree_record
    from .staleness import working_source
    files = {}
    work = working_source(cfg, name)
    built = {row.get("working_source_sha256"), row.get("source_sha256")}
    built.update((v.get("hashes") or {}).get("source_sha256")
                 for v in versions.catalog_versions(cfg.data_dir, artifacts=[name])
                 if isinstance(v, dict) and versions.artifact_of(v) == name)
    if work is not None and demo_state.source_sha256(work) not in built:
        files[""] = work
    tree = os.path.realpath(os.path.join(cfg.workdir, name, "tree"))
    saved = _saved_tree(cfg, name)
    if saved is False:
        return refuse(409, "request", "source_unknown", "The saved source files could not be kept.")
    if saved is not None:
        # the saved text, never the work tree's compiled one, kept unless it is the version's
        art = demo_state.artifact(cfg.data_dir, name)
        if posted_tree.digest(saved) != (art or {}).get("posted_tree"):
            files.update(saved["files"])
    elif os.path.exists(tree):
        if not os.path.isdir(tree) or not tree.startswith(os.path.realpath(cfg.workdir) + os.sep + name + os.sep):
            return refuse(409, "request", "source_unknown", "The saved source files could not be kept.")
        try:
            live = tree_record.digest(tree)
            record = tree_record.read(cfg.workdir, name)
            unchanged = record is not None and "source" not in record and live == record["files"]
            if not unchanged:
                # Read the whole saved tree, including unused headers and any authored originals the inline
                # pre-pass kept beside its rewrites. A later files-form build clears these leftover files.
                for rel, sha in live.items():
                    path = os.path.realpath(os.path.join(tree, rel))
                    if not path.startswith(tree + os.sep) or sha.startswith("symlink:"):
                        return refuse(409, "request", "source_unknown", "The saved source files could not be kept.")
                    with open(path, encoding="utf-8") as f:
                        files[rel] = f.read()
        except (OSError, UnicodeError):
            return refuse(409, "request", "source_unknown", "The saved source files could not be kept.")
    return _draft(cfg, name, files, _working(cfg, name)) if files else None


def _has_mode(cfg, name, verify) -> bool:
    """Whether kernel ``name``'s current build already has the mode its reference twin is built in that
    ``verify`` asks for, read from its build record (look_measure.stored_verify): verbatim for "off", a
    split for "full" or "manual", whose proof may be scoped to some kernels (the twin follows the split,
    and a rebuild of the kernel would scope it again); None asks for none."""
    if verify is None:
        return True
    have = stored_verify(cfg.data_dir, versions.alias_version_id(cfg.data_dir, name + ".json"), name)
    return have in ((verify,) if verify in NO_PROOF_MODES else ("full", "scoped"))


def _one(cfg, item, original, verify=None):
    """Rebuild one item. ``verify`` is the request's mode for it; None keeps the mode it was built in."""
    from .project2_store import artifact_project_of
    from .op_worker import _op_tool_scope
    name = item["name"]
    prov = artifact_project_of(cfg, name)
    kernel = kernel_of(name)
    if is_twin(name) and index_row(cfg.data_dir, kernel):
        from .ref_blocks_build import SUPERSEDED, build_stated
        from .staleness import refusal as stale
        # not the serve's default GPU's arch, as the dispatch gate does: a rebuild builds for the kernel's own
        if not (original is None and _has_mode(cfg, kernel, verify)
                and stale(cfg, "sassrun", {"name": kernel}, architecture=False) is None):
            # the kernel is behind too, or asked for in another mode: it builds first
            code, reply = _one(cfg, {"name": kernel}, original, verify)
            if not reply.get("ok"):
                return code, reply
        # then this source's reference, as a compare naming it would build it, in the kernel's mode; it pins nothing
        code, reply = build_stated(cfg, kernel)
        if not reply.get("ok"):
            return code, reply
        twin = reply.get("ref_twin") or reply.get("ref_blocks")
        if not isinstance(twin, dict):
            return refuse(409, "request", "no_reference",
                          f"{kernel!r}'s source no longer states a reference, so this one was not rebuilt.")
        if not twin.get("ok") and twin.get("stage") != SUPERSEDED:   # superseded: a newer build of it meanwhile
            return refuse(409, twin.get("stage") or "ref_build", twin.get("code") or "ref_build",
                          f"{kernel!r}'s reference was not rebuilt: {twin.get('error') or 'no reason given'}")
        return 200, {"ok": True, "version_id": twin.get("version_id")
                     or versions.alias_version_id(cfg.data_dir, name + ".json")}
    kept = None
    if prov:
        from .project2 import _op_project_build
        body = {"id": prov[0], "target": prov[1], "_rebuild_existing": True}
        # without one the target keeps its own mode (project2._build_target_once)
        if verify is not None:
            body["verify"] = verify
        if "version_id" in item:
            body["_if_version"] = item["version_id"]
        with _op_tool_scope(cfg, {"name": name}):
            code, reply = _op_project_build(cfg, body)
    else:
        row = index_row(cfg.data_dir, name)
        if row is None:
            return refuse(404, "request", "unknown_artifact", "This item is no longer available.")
        body = _source_body(cfg, name, row, original)
        if body is None:
            return refuse(409, "request", "source_unknown", "The source needed to rebuild this item is unavailable.")
        if original == "restore" and demo_state.shipped_sources().get(name):
            kept = _keep_unbuilt(cfg, name, row)
            if isinstance(kept, tuple):
                return kept  # the drafts store refused it, and restoring now would lose the text
        if verify is not None:
            body["verify"] = verify
        if "version_id" in item:
            body["_if_version"] = item["version_id"]
        body["_rebuild_existing"] = True
        with _op_tool_scope(cfg, {"name": name}):
            code, reply = recompile._op_recompile(cfg, body)
    if reply.get("ok"):
        code, reply = _apply_and_twin(cfg, name, code, reply)
    if kept:
        # offered back ("Unbuilt edits from …") on the state the restore left, wherever it stopped
        state = _working(cfg, name)
        moved = _draft(cfg, name, kept["files"], state, moving=kept) if state != kept["state"] else kept
        kept = moved if isinstance(moved, dict) else kept
        reply = dict(reply, kept_draft={"id": kept["id"], "base_state": kept["state"]})
    return code, reply


def _apply_and_twin(cfg, name, code, reply):
    from .op_worker import _op_tool_scope
    art = demo_state.artifact(cfg.data_dir, name)
    source = "\n".join(f.get("orig_source", "") for f in art.get("files", []) if isinstance(f, dict))
    source = art.get("orig_source") or source
    if (reply.get("inline_sass") or {}).get("blocks") or "__sass__(" in source:
        from .checkout_ops import expect_now
        from .inline_sass_ops import _op_inline_sass
        with _op_tool_scope(cfg, {"name": name}):
            # the state the rebuild made
            code, applied = _op_inline_sass(cfg, {"name": name, "verify": "inline", "expect": expect_now(cfg, name)})
        if not applied.get("ok"):
            return code, applied
    return code, reply


def op_rebuild(cfg, body):
    """Rebuild selected items in order; keep history and record no measurements."""
    error = items_error(body)
    if error:
        return refuse(400, "request", "bad_request", error)
    from .agent_copy import use_your_copy
    # Apply the same write permission as each underlying build before any item changes.
    for item in body["items"]:
        name = item["name"]
        for n in (name, kernel_of(name)):
            forbidden = use_your_copy(cfg.workdir, "recompile", {"name": n}, cfg.actor)
            if forbidden is not None:
                return forbidden
    results = []
    for item in body["items"]:
        if "version_id" in item and versions.alias_version_id(
                cfg.data_dir, item["name"] + ".json") != item["version_id"]:
            return refuse(409, "request", "subject_moved", "This item changed. Refresh and try again.")
    # A twin goes after its kernel, whose rebuild would leave it stale, and then builds only itself: no build of the
    # kernel builds its twin, so one named beside its kernel is built after it rather than left out.
    kernels = {item["name"] for item in body["items"] if not is_twin(item["name"])}
    selected = sorted(body["items"], key=lambda item: is_twin(item["name"]))
    for i, item in enumerate(selected):
        stages.note(rebuild={"index": i + 1, "total": len(selected)})
        from .exptree import recorded_build as exptree_recorded_build
        original = None if is_twin(item["name"]) and kernel_of(item["name"]) in kernels else body.get("original")
        code, reply = exptree_recorded_build(cfg, item["name"], lambda: _one(cfg, item, original, body.get("verify")))
        results.append({"name": item["name"], "ok": reply.get("ok", False), "version_id": reply.get("version_id"),
                        **({"kept_draft": reply["kept_draft"]} if reply.get("kept_draft") else {})})
        if not reply.get("ok"):
            return code, dict(reply, rebuilt=results)
    return 200, {"ok": True, "stage": "done", "rebuilt": results}
