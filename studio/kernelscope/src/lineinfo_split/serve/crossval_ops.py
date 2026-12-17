"""On-demand independent-oracle cross-validation ops (/api/crossval,
/api/crossval_rw, /api/crossval_asm) and their UI-state kind helper."""
from __future__ import annotations

import hashlib
import os
import shutil
import time
from typing import Tuple


from .. import public_gpu
from ..occupancy import canon_arch
from .validate import (_OpConfig, _artifact_dir, _check_launch_bounds, _dim,  # noqa: E402
                       _exc_payload, _ms, _req_name, _safe_dir_chain,
                       _kernel_part, _validated_arch)
from .patches import (_active_cubin, _find_source, _load_patches,
                      _sha256_file)

# Cross-validation against an independent source (sass_isa): the value check
# runs on the boundary, R/W and assembler checks are hermetic. A missing piece
# or unsupported input is ``unavailable``, never a disagreement.
_UNAVAILABLE_ERRORS = {
    "value": ("environment", "vtrace-unsupported"),
    "rw": ("environment", "oracle-load"),
    "asm": ("environment", "no-schema", "not-a-cubin", "oracle-load"),
}


def _verdict_kind(check: str, v: dict) -> str:
    """A verdict's UI ``kind``: ok, issues, unavailable or error."""
    err = v.get("error")
    if err in _UNAVAILABLE_ERRORS[check]:
        return "unavailable"
    if err:
        return "error"
    return "ok" if v.get("ok") else "issues"


#: what the value check says on a verbatim build (verify "off"), whose cubin is the source as written
VERBATIM_NOTE = (
    "this kernel's build is verbatim (verify \"off\": the source as written, every statement "
    "whole), and the value check compiles and checks its own line-split rewrite of the source, "
    "which this build never made: its verdict is about that rewrite's SASS, not the cubin this "
    "build serves")
QUICK_NOTE = (
    "this kernel's build is a quick split (verify \"quick\"): it serves nvcc's compile of the source "
    "as written and compiled its split once only to place its rows, so no proof ties the two, and the "
    "value check compiles and checks its own line-split rewrite of the source: its verdict is about "
    "that rewrite's SASS, not the cubin this build serves")

CROSSVAL_KEYS = frozenset({"name", "kernel", "function", "arch", "gpu_type",
                           "include_wave", "grid", "block"})
CROSSVAL_RW_KEYS = frozenset({"name"})
CROSSVAL_ASM_KEYS = frozenset({"name"})


def _op_hermetic_check(cfg: _OpConfig, body: dict, check: str,
                       cross_validate) -> Tuple[int, dict]:
    """The two hermetic checks against the cubin the SASS pane shows, so no
    verdict sits green beside unchecked patched SASS."""
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    path, cubin_sha, target, refusal = _active_cubin(cfg, name)
    if refusal is not None:
        return refusal
    t0 = time.monotonic()
    try:
        v = cross_validate(path)
    except Exception as e:                 # never a traceback to the client
        return 200, _exc_payload("crossval_" + check, e)
    v = dict(v)
    v.update(name=name, cubin_sha256=cubin_sha, target=target,
             kind=_verdict_kind(check, v),
             elapsed_ms=_ms(t0))
    if target.get("matches_stack") is False:
        v["stale_warning"] = (
            f"the p{target['patch_id']} cubin on disk no longer matches the "
            "patch-stack record — this verdict is for the ON-DISK cubin, not "
            "the recorded stack state")
    return 200, {"ok": True, "stage": "done", "name": name, "check": check,
                 "verdict": v, "elapsed_ms": v["elapsed_ms"]}


def _op_crossval_asm(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/crossval_asm — prove sass-isa's assembler reproduces
    ptxas's OWN bytes.

    Each instruction is re-assembled from its own disassembled text and the
    non-control bits are compared.  A byte disagreement is ``issues``; an
    environment or schema refusal is ``unavailable``, never a mismatch."""
    from .. import crossval_asm
    return _op_hermetic_check(cfg, body, "asm", crossval_asm.cross_validate_asm)


def _op_crossval_rw(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/crossval_rw — prove sassflow's per-instruction register
    read/write model agrees with sass-isa's independent sass_rw oracle over
    the active cubin."""
    from .. import crossval_rw
    return _op_hermetic_check(cfg, body, "rw", crossval_rw.cross_validate_rw)


def _op_crossval(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/crossval — prove the source-level VALUE trace agrees
    bit-for-bit with sass-isa's SASS-level vtrace at every exactly-mapped
    point.

    EXPENSIVE: it recompiles the split cubin and RUNS the kernel on the
    boundary (three items, one dispatch), so only an explicit user action
    reaches it.  It returns 200 with a ``verdict`` unless the REQUEST is
    malformed; a missing boundary or sass_isa tooling is ``unavailable``,
    not an error.  ``gpu_type`` picks the GPU like every run; the selected
    GPU's arch drives the compile (docs/KBOX_BOUNDARY.md §4)."""
    from .. import crossval
    from .run import validated_gpu_type
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    arch, bad = _validated_arch(body, cfg, runs=True)
    if bad is not None:
        return bad
    gpu_type, gt_err = validated_gpu_type(body, cfg)
    if gt_err is not None:
        return gt_err
    kernel = body.get("kernel", body.get("function"))     # `function` everywhere else
    if not isinstance(kernel, str) or not kernel:
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "missing 'kernel' (the __global__ function to "
                              "cross-validate; 'function' is accepted too)"}
    include_wave = body.get("include_wave", False)
    if not isinstance(include_wave, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'include_wave' must be a boolean"}
    from .import_ops import imported_refusal, is_imported
    _imp = is_imported(cfg, name)
    if _imp is not None:
        return imported_refusal(name, _imp, "crossval (it recompiles the "
                                "source with value probes)")
    src_path = _find_source(cfg, name)
    if src_path is None:
        return 404, {"ok": False, "stage": "request", "code": "unknown_artifact",
                     "error": f"unknown name {name!r}: POST /api/recompile first"}
    from ..source_text import file_refusal
    bad = file_refusal(src_path, os.path.basename(src_path))    # by name, before its split or compile
    if bad is not None:
        return 200, bad
    artifact_dir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return 200, {"ok": False, "stage": "persist", "error": dir_err}
    try:
        grid = _dim(body.get("grid"), (1, 1, 1))
        block = _dim(body.get("block"), (32, 1, 1))
    except (ValueError, TypeError) as e:
        return 400, {"ok": False, "stage": "request", "error": str(e)}
    why = _check_launch_bounds(grid, block)
    if why is not None:
        return 400, {"ok": False, "stage": "request", "error": why}

    src_sha = _sha256_file(src_path)      # the binding below re-reads it under the build lock
    t0 = time.monotonic()
    ok_env, ewhy = crossval.available()
    if not ok_env:                              # unavailable, not an error
        v = {"schema": "lineinfo-split/crossval@1", "ok": False,
             "error": "environment", "detail": ewhy}
    else:
        wdir = _safe_dir_chain(
            artifact_dir, ("crossval", _kernel_part(kernel)))
        if wdir is None:
            return 200, {"ok": False, "stage": "persist",
                         "error": "refusing crossval workdir: a component "
                                  "is a symlink or not a directory"}
        done, refusal = _crossval_in(cfg, name, kernel, src_path, wdir, arch=arch, grid=grid,
                                     block=block, include_wave=include_wave, gpu_type=gpu_type)
        if refusal is not None:
            return refusal
        src_path, src_sha, v = done
    v = dict(v)
    if v.get("ok") is False:
        # a check a public serve's GPU limit stopped is a note on the page, not an error (public_gpu.marked)
        v.update(public_gpu.cut_in(v.get("detail")) or {})
    v.update(name=name, kernel=kernel, arch=arch, source_sha256=src_sha,
             kind=_verdict_kind("value", v),
             elapsed_ms=_ms(t0))
    from ..versions import read_artifact
    from .look_measure import is_verbatim
    try:
        # the artifact says it, one built before its `verbatim` field too, which no build record does
        art = read_artifact(cfg.data_dir, name)
        verbatim, quick = is_verbatim(art), bool(art.get("quick"))
    except Exception:                       # noqa: BLE001 — a note only
        verbatim = quick = False
    if verbatim or quick:
        # crossval compiles and checks its own line-split rewrite of the source, which a verbatim
        # build never makes and a quick build never proves: say so, never pass its verdict off as
        # the served cubin's
        v["verbatim_note"] = VERBATIM_NOTE if verbatim else QUICK_NOTE
    if include_wave and isinstance(v.get("sass_wave"), dict):
        wave = dict(v.pop("sass_wave"))
        try:
            from ..versions import alias_version_id, descriptor_of
            candidate_id = alias_version_id(cfg.data_dir, f"{name}.json")
            descriptor = descriptor_of(cfg.data_dir, candidate_id, kernel=name)
        except Exception:
            candidate_id, descriptor = None, None
        captured_cubin_sha = wave.get("captured_cubin_sha256")
        selected_cubin_sha = ((descriptor or {}).get("hashes") or {}).get(
            "cubin_sha256")
        selected_arch = ((descriptor or {}).get("target") or {}).get("arch")
        exact_cubin = bool(
            candidate_id and captured_cubin_sha and selected_cubin_sha
            and captured_cubin_sha == selected_cubin_sha
            # canonical arch names: a spelling difference would unattach the wave from its version
            and (selected_arch is None
                 or (canon_arch(selected_arch) or selected_arch)
                 == (canon_arch(arch) or arch)))
        version_id = candidate_id if exact_cubin else None
        wave["version_id"] = version_id
        wave["source_sha256"] = src_sha
        wave["version_attachment"] = {
            "status": "exact-cubin" if exact_cubin else "unattached",
            "candidate_version_id": candidate_id,
            "captured_cubin_sha256": captured_cubin_sha,
            "selected_cubin_sha256": selected_cubin_sha,
            "reason": (None if exact_cubin else
                       "the independently compiled capture cubin does not "
                       "byte-match a catalogued immutable version"
                       + ("; this build is %s, so its cubin is the source as written, never the "
                          "rewrite crossval compiles" % ("verbatim" if verbatim else "a quick split")
                          if verbatim or quick else "")),
        }
        from .validate import _sanitize_name
        from .. import captures
        wave_id, fname = captures.publish_sass_trace(
            cfg.data_dir, wave, f"{_sanitize_name(name)}__{_kernel_part(kernel)}",
            source="crossval", kernel=name, catalog={"artifact": name,
                                         "artifact_file": f"{name}.json",
                                         "kernel": kernel, "arch": arch})
        v["sass_wave_ref"] = {
            "schema": "lineinfo-split/sass-trace-ref@1",
            "id": wave_id, "file": fname,
            "version_id": version_id,
            "coverage": wave.get("coverage"),
            "fidelity": wave.get("fidelity"),
        }
    pj = _load_patches(cfg.workdir, name)
    if pj.get("stack"):
        # the value check recompiles the source, proving nothing about patched
        # bytes: with a stack active the verdict says it checked the unpatched artifact
        v["patch_stack_note"] = (
            f"a SASS patch stack is active (top p{pj['stack'][-1]}); this "
            "value check proves the source-built artifact, NOT the patched "
            "SASS currently shown")
    return 200, {"ok": True, "stage": "done", "name": name, "kernel": kernel,
                 "check": "value", "verdict": v, "elapsed_ms": v["elapsed_ms"]}


def _crossval_in(cfg: _OpConfig, name: str, kernel: str, src_path: str, wdir: str, *, arch,
                 grid, block, include_wave: bool, gpu_type):
    """``name``'s ``kernel`` cross-validated working in ``wdir`` -> ``((the source compiled, its
    sha256, the verdict), None)`` or ``(None, refusal)``. The source copy it compiles is
    removed when it ends."""
    from .. import crossval
    # read and compiled with the build's include dirs, defines and flags (its math: an IEEE
    # crossval of a fast-math build checks other SASS), a tree's beside its main
    bound, refusal = _bound_source(cfg, name, src_path, wdir)
    if refusal is not None:
        return None, refusal
    src_path, src_sha, tree, includes, defines, flags, copy = bound
    try:
        v = crossval.cross_validate(
            src_path, kernel, arch=arch, grid=grid, block=block,
            workdir=wdir, include_sass_wave=include_wave,
            gpu_type=gpu_type, includes=includes, tree=tree, defines=defines,
            nvcc_flags=flags)
    except Exception as e:             # never a traceback to the client
        return None, (200, _exc_payload("crossval", e, kernel=kernel))
    finally:
        if copy is not None:
            shutil.rmtree(copy, ignore_errors=True)
    return (src_path, src_sha, v), None


def _bound_source(cfg: _OpConfig, name: str, src_path: str, wdir: str):
    """What crossval compiles -> ``((src_path, its sha256, tree, includes, defines, nvcc flags,
    copy), None)`` or ``(None, refusal)``. All read under the build lock, so the source, the
    flags and the tree are one build's, and the tree must be the one the base cubin was built
    from, which a build that failed after rewriting it is not (serve/tree_record.py).
    The source (a tree build's whole tree) is then copied into ``wdir`` and every path moved
    into the copy, which the caller removes; a refusal leaves no copy."""
    from . import tree_record
    from ..items import buildlock
    from .buildmemo import defines_of, recorded_build, source_build
    from .nvcc_policy import validate_flags
    from .patches import _find_cubin
    from .run.verdict import artifact_nvcc_flags
    from .. import versions
    from ..verify import into_copy
    with buildlock.build_lock(cfg.data_dir, name):
        tree, includes, defines = source_build(cfg.workdir, cfg.data_dir, name, src_path)
        try:
            flags = artifact_nvcc_flags(versions.artifact_path(cfg.data_dir, name))
        except OSError:
            flags = None
        if flags is not None:
            # never past a tightened operator policy, as the trace reads them
            flags, why = validate_flags(defines_of(recorded_build(cfg.data_dir, name), flags)[0],
                                        policy=cfg.nvcc_flags_policy, label="artifact.nvcc_flags")
            if why is not None:
                return None, (400, {"ok": False, "stage": "request", "error": why})
        cubin = _find_cubin(cfg, name)
        held = _sha256_file(cubin) if cubin else None
        if tree is None:
            # a single source compiles from a copy too, and must be the source that build
            # compiled. The files its build read beside it are copied with it and
            # held to the record, and its includes are found in the copy; a record
            # that does not list them still finds them beside the original (cross_validate's
            # default directory)
            rels = tree_record.beside(cfg.workdir, name)
            copy, why = tree_record.private_copy(src_path, wdir, rels or ())
            if why is not None:
                return None, (200, {"ok": False, "stage": "persist", "error": why})
            src = os.path.join(copy, os.path.basename(src_path))
            why = tree_record.source_moved(cfg.workdir, name, src, held)
            if why is not None:
                shutil.rmtree(copy, ignore_errors=True)
                from .expect_version import source_not_built
                return None, source_not_built(cfg.workdir, name, why, True,
                                              hint=f"build {name} again (recompile), "
                                                   "which writes its source again and records what "
                                                   "it reads")
            live = os.path.dirname(os.path.abspath(src_path))
            if rels is None:
                return (src, _sha256_file(src), None, [live] + list(includes or []), defines,
                        flags, copy), None
            # every directory the compile searches in the live one names its copy, raw -I flags
            # included, as for a tree
            moved, why = tree_record.flags_into_copy(flags, live, copy)
            if why is not None:
                shutil.rmtree(copy, ignore_errors=True)
                return None, (400, {"ok": False, "stage": "request", "error": why})
            return (src, _sha256_file(src), None, [copy] + into_copy(live, copy, includes or []),
                    defines, moved, copy), None
        why = tree_record.moved(cfg.workdir, name, tree, held)
        if why is not None:
            from .expect_version import source_not_built
            return None, source_not_built(cfg.workdir, name, why, False, hint=(
                f"build {name} again (project_build for a project target, recompile "
                "otherwise), which rewrites its tree"))
        copy, why = tree_record.private_copy(tree, wdir)
        if why is not None:
            return None, (200, {"ok": False, "stage": "persist", "error": why})
    moved, why = tree_record.flags_into_copy(flags, tree, copy)
    if why is not None:
        shutil.rmtree(copy, ignore_errors=True)
        return None, (400, {"ok": False, "stage": "request", "error": why})
    rel = os.path.relpath(os.path.realpath(src_path), os.path.realpath(tree))
    src = os.path.join(copy, rel)
    return (src, _sha256_file(src), copy, into_copy(tree, copy, includes or []), defines,
            moved, copy), None
