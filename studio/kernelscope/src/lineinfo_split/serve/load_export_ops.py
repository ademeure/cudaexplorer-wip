"""Export a verified SASS edit of an imported kernel as a load entry (``kscope-load@1``).

The user's own Triton or CuTe DSL program loads the entry in place of the cubin it builds
(``kscope_capture``'s loader: capture/README.md, "Load an edited kernel back into your
program"). The entry records the import's code identity, so the loader refuses a program whose
kernel has changed since the import. Only a patch whose verification passed, made on the
import's current cubin, is exported.
"""
from __future__ import annotations

import base64
import hashlib
import re
from typing import Tuple

from .. import import_artifact as _ia
from .._capture import load_module
from ..launch.records import read_marker
from ..patch_stack import _generation, _load_patches, _patch_id
from .validate import _OpConfig

LOAD_EXPORT_KEYS = frozenset({"name", "patch_id"})
#: a kernel name that is a path under the work directory and nothing more, as long as an import's
#: (kscope_capture/load.py:ENTRY_NAME_RE); an import is usually ``imp__<subject>``, but a starting
#: kernel's is named for the workspace (starting_kernels.py)
_KERNEL_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-]{0,164}")


def _refuse(http: int, code: str, error: str, stage: str = "request", **extra):
    return http, {"ok": False, "stage": stage, "code": code, "error": error, **extra}


def _read_art_import(data_dir: str, name: str) -> dict:
    """The artifact's ``import`` block (the bundle's producer options among it), or {}."""
    from .. import versions
    try:
        art = versions.read_artifact(data_dir, name)
    except (OSError, ValueError):
        return {}
    imp = art.get("import") if isinstance(art, dict) else None
    return dict(imp, arch=art.get("arch")) if isinstance(imp, dict) else {}


def _op_load_export(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A verified patch of an imported kernel as a ``kscope-load@1`` entry: its manifest and
    files (base64), ready to write under a load directory."""
    from . import patches as P
    name = body.get("name")
    if not isinstance(name, str) or not name:
        return _refuse(400, "bad_request", "'name' is required: the imported kernel's name, "
                       "usually imp__<subject>")
    L = load_module()
    if not _KERNEL_NAME_RE.fullmatch(name):
        return _refuse(400, "bad_name", "'name' must be an imported kernel's name: "
                       "[A-Za-z0-9_-] only, at most 165 characters")
    raw_pid = body.get("patch_id")
    if raw_pid is not None and _patch_id(raw_pid) is None:
        return _refuse(400, "bad_type", "'patch_id' must be a patch id (an integer of 1 or more)")
    marker = read_marker(cfg.workdir, name)
    if marker is None:
        return _refuse(404, "not_imported", f"{name!r} is not an imported kernel; load_export "
                       "exports a SASS edit of a kernel imported from Triton or CuTe DSL")
    # the program's loader finds the entry by the import's own name for the subject, whatever this
    # workspace calls the kernel
    entry = _ia.artifact_name(str(marker.get("subject") or ""))
    if not L.ENTRY_NAME_RE.fullmatch(entry):
        return _refuse(409, "not_loadable", f"{name!r} imports subject {marker.get('subject')!r}, "
                       "which names no load entry")
    dsl = marker.get("dsl")
    if dsl not in L.DSLS:
        return _refuse(400, "dsl_not_loadable", f"{name!r} is a {dsl} import; an edit is "
                       f"loaded back into {' and '.join(L.DSLS)} programs only")
    pj = _load_patches(cfg.workdir, name)
    load_refusal = P._history_load_refusal(pj, name)
    if load_refusal is not None:
        return load_refusal
    pid = raw_pid if raw_pid is not None else (pj["stack"][-1] if pj.get("stack") else 0)
    if not pid:
        return _refuse(409, "no_patch", f"{name!r} has no SASS edit to export: its active state "
                       "is the imported cubin", hint="edit its SASS, or name a patch_id "
                       "(patches lists them)")
    rec = (pj.get("patches") or {}).get(str(pid))
    if not isinstance(rec, dict):
        return _refuse(404, "unknown_patch", f"{name!r} has no patch p{pid}",
                       hint="patches lists them")
    gate = P._verification_gate(cfg, name, rec, pid, action="export")
    if gate is not None:
        code, payload = gate
        payload.setdefault("code", "patch_unverified")
        return code, payload
    gen = _generation(pj)
    if rec.get("generation") != gen:
        return _refuse(409, "stale_patch", f"p{pid} was made on an earlier import of {name!r} "
                       f"(generation {rec.get('generation')}, now {gen})")
    edited_path, why = P._record_cubin_path(cfg, name, rec)
    if why is not None:
        return _refuse(409, "patch_bytes", f"p{pid} cannot be exported: {why}")
    base_path = P._find_cubin(cfg, name)
    if base_path is None:
        return _refuse(409, "no_cubin", f"{name!r} has no imported cubin on disk")
    with open(base_path, "rb") as fh:
        base = fh.read()
    with open(edited_path, "rb") as fh:
        edited = fh.read()
    edited_sha = hashlib.sha256(edited).hexdigest()
    if edited_sha != str(rec.get("sha256", "")).lower():
        # the file was checked by path a moment ago; these are the bytes that are exported
        return _refuse(409, "patch_bytes", f"p{pid} cannot be exported: its cubin changed on "
                       f"disk while it was read ({edited_sha[:12]} read, "
                       f"{str(rec.get('sha256'))[:12]} recorded)")
    base_sha = hashlib.sha256(base).hexdigest()
    if base_sha != marker.get("cubin_sha256"):
        return _refuse(409, "base_changed", f"the imported cubin of {name!r} on disk "
                       f"({base_sha[:12]}) is not the one import.json names "
                       f"({str(marker.get('cubin_sha256'))[:12]})")
    if edited_sha == base_sha:
        # loaded, it would 'run the edit' while the code the program built runs
        return _refuse(409, "no_change", f"p{pid} changes nothing: its cubin is the imported one",
                       hint="export a patch that edits the SASS")
    imp = _read_art_import(cfg.data_dir, name)
    options = (imp.get("producer") or {}).get("options") or {}
    if dsl == "triton" and "num_warps" not in options:
        # with no compile choices, every other build of the kernel (an autotune config, another
        # specialisation) would look like this one with changed code, and be refused
        return _refuse(409, "no_compile_choices", f"{name!r} was imported without Triton's "
                       "compile choices, so a program's other builds of its kernel cannot be "
                       "told from it", hint='Import a capture with recorded launches to use this feature.')
    vid = rec.get("version_id")
    if not vid:
        from ..versions import alias_version_id
        vid = alias_version_id(cfg.data_dir, f"patch:{name}:p{pid}")
    try:
        manifest, files = L.make_entry(
            base=base, edited=edited, subject=marker["subject"], dsl=dsl,
            arch=imp.get("arch"), triton=options,
            kernelscope={"name": name, "patch_id": pid, "version_id": vid, "generation": gen,
                         "verification": "passed", "base_cubin_sha256": base_sha})
    except L.LoadError as e:
        return _refuse(409, "not_loadable", f"p{pid} cannot be loaded into a program: {e}")
    return 200, {
        "ok": True, "stage": "done", "name": name, "subject": marker["subject"], "dsl": dsl,
        "arch": imp.get("arch"), "patch_id": pid, "version_id": vid, "entry": entry,
        "manifest": manifest,
        "files": {f"{entry}/{rel}": base64.b64encode(data).decode()
                  for rel, data in files.items()},
        "hint": ('The capture export is ready to download.')}
