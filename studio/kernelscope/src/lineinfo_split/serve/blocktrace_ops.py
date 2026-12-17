"""``POST /api/trace {"scope": "block"}``: the block-scoped value trace
(docs/INLINE_SASS.md §15).

A mode of /api/trace, not a second endpoint, so both launch the kernel the same
way: every ``op_trace`` gate runs first, and this module owns only the two
builds, captures, diff and storage. Captures persist as ordinary ``trace@1``
files and the diff as a ``tdiff@1`` in ``tindex``; a ``block_trace`` stamp on
each row names its side.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

from .. import versions
from ..stamps import utc_stamp

__all__ = ["validate_request", "run_kernel", "SCOPES"]

SCOPES = ("parts", "block")

# firings kept per (point, thread): each multiplies the probe table
MAX_ITERS = 64


def validate_request(body: dict) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """``({...}, None)`` or ``(None, (code, payload))``, before any toolchain or boundary work."""
    scope = body.get("scope", "parts")
    if not isinstance(scope, str) or scope not in SCOPES:
        return None, (400, {
            "ok": False, "stage": "request",
            "error": f"'scope' must be one of {list(SCOPES)} or absent "
                     "('parts' = the whole kernel's sub-expressions; "
                     "'block' = only the __sass__ block boundaries and "
                     "__trace__ calls)"})
    if scope == "parts":
        for key in ("blocks", "marks", "iters", "reference", "sb_scope", "ops", "lines"):
            if key in body:
                return None, (400, {
                    "ok": False, "stage": "request",
                    "error": f"'{key}' belongs to the block-scoped trace; "
                             "send 'scope': 'block' to use it"})
        return {"scope": "parts"}, None

    blocks = body.get("blocks")
    if blocks is not None:
        if not isinstance(blocks, list) or not blocks or any(
                isinstance(b, bool) or not isinstance(b, int) or b < 0
                for b in blocks):
            return None, (400, {
                "ok": False, "stage": "request",
                "error": "'blocks' must be a non-empty list of __sass__ "
                         "block ids (0-based, in source order) or absent "
                         "for every block"})
        blocks = sorted(set(int(b) for b in blocks))
    marks = body.get("marks", True)
    if not isinstance(marks, bool):
        return None, (400, {"ok": False, "stage": "request",
                            "error": "'marks' must be a boolean (false drops "
                                     "the __trace__ points) or absent"})
    reference = body.get("reference", True)
    if not isinstance(reference, bool):
        return None, (400, {
            "ok": False, "stage": "request",
            "error": "'reference' must be a boolean (false skips the "
                     "'else' twin, so there is no diff) or absent"})
    iters = body.get("iters", 1)
    if isinstance(iters, bool) or not isinstance(iters, int) \
            or not 1 <= iters <= MAX_ITERS:
        return None, (400, {
            "ok": False, "stage": "request",
            "error": f"'iters' must be an int 1..{MAX_ITERS} (firings kept "
                     "per point per thread) or absent. 1 keeps the LAST "
                     "firing and still counts every one; more than 1 makes "
                     "the probe read its own counter, which the patched "
                     "kernel's schedule may refuse"})
    ops = body.get("ops", True)
    if not isinstance(ops, bool):
        return None, (400, {
            "ok": False, "stage": "request",
            "error": "'ops' must be a boolean (true, the default, also records every CUDA "
                     "operation of the kernel outside its blocks; false records the blocks "
                     "and __trace__ calls alone) or absent"})
    lines = body.get("lines")
    if lines is not None:
        if (not isinstance(lines, list) or len(lines) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in lines)
                or lines[0] > lines[1]):
            return None, (400, {
                "ok": False, "stage": "request",
                "error": "'lines' must be [first, last], 1-based source lines with first <= last "
                         "(only the CUDA operations on those lines are recorded), or absent"})
        if not ops:
            return None, (400, {
                "ok": False, "stage": "request",
                "error": "'lines' picks which CUDA operations are recorded, and 'ops': false "
                         "records none: send one or the other"})
        lines = [int(lines[0]), int(lines[1])]
    sb_scope = body.get("sb_scope")
    if sb_scope is not None and sb_scope not in (
            "block", "program", "program+stalls"):
        return None, (400, {
            "ok": False, "stage": "request",
            "error": "'sb_scope' must be 'block', 'program' or "
                     "'program+stalls' (whose control words the scheduler "
                     "may regenerate) or absent to try block, then program, then "
                     "program+stalls"})
    return {"scope": "block", "blocks": blocks, "marks": marks, "ops": ops, "lines": lines,
            "reference": reference, "iters": iters, "sb_scope": sb_scope}, None


def user_source(cfg, name: str, src_path: str, art: Optional[dict] = None
                ) -> Tuple[bytes, str, Optional[str]]:
    """The user's own text and its display name. The ``<name>.cu`` beside the
    cubin is the marked twin (blocks rewritten to marker glue), so both twins
    build from ``orig_source``: of ``art``, the artifact the caller bound under
    the build lock, else of ``<name>.json`` as it is now."""
    if art is None:
        try:
            art = versions.read_artifact(cfg.data_dir, name)
        except OSError as e:
            return b"", "", f"cannot read the artifact {name}.json: {e}"
        except ValueError as e:
            return b"", "", f"artifact {name}.json is not JSON: {e}"
    files = art.get("files") if isinstance(art.get("files"), list) else []
    label = None
    text = None
    for item in files:
        if isinstance(item, dict) and isinstance(item.get("orig_source"), str):
            label = item.get("path") or label
            text = item["orig_source"]
            break
    if text is None and isinstance(art.get("orig_source"), str):
        text = art["orig_source"]
    if text is None:
        return b"", "", (f"artifact {name}.json carries no original source, "
                         "so the __sass__ blocks it was built from cannot be "
                         "recovered; POST /api/recompile again")
    if not label:
        label = os.path.basename(src_path) or (name + ".cu")
    return text.encode("utf-8"), os.path.basename(label), None


def tree_includes(cfg, name: str, src_path: str, workdir: str, art: Optional[dict] = None,
                  build: Optional[dict] = None
                  ) -> Tuple[Optional[List[str]], Optional[str], Optional[str]]:
    """A tree artifact's other files, written under ``workdir/tree`` as the artifact records them
    -> ``(-I dirs, the directory the twins compile in, None)``, ``([], None, None)`` for a one-file
    artifact, or ``(None, None, why)``.

    The twins compile beside the main's place in the copy, as the build compiled the main, so a
    quoted include finds the main's own directory first and an angle include never does; the -I
    dirs are the tree's include dirs, as the build recorded them. A KernelScope token in any other
    file of the unit refuses by name: only the main is rewritten."""
    from ..inline_sass.rewrite import has_kscope_token
    from .buildmemo import recorded_build, tree_search_dirs
    tree = os.path.realpath(os.path.join(cfg.workdir, name, "tree"))
    if not os.path.realpath(src_path).startswith(tree + os.sep):
        return [], None, None
    try:
        if art is None:
            art = versions.read_artifact(cfg.data_dir, name)
        rows = [r for r in (art.get("files") or []) if isinstance(r, dict)]
    except (OSError, ValueError, AttributeError) as e:
        return None, None, f"cannot read the artifact {name}.json: {e}"
    main = str((rows[0] if rows else {}).get("path") or "")
    copy = os.path.join(workdir, "tree")
    if os.path.islink(copy):
        os.unlink(copy)                    # never write through a link planted there
    shutil.rmtree(copy, ignore_errors=True)
    if os.path.lexists(copy):
        return None, None, f"cannot clear the block trace's copy of the tree at {copy}"

    def unclean(rel):
        return None, None, (f"artifact {name}.json lists a project file {rel!r} it carries no clean "
                            "relative path or text for; POST /api/recompile again")
    for row in rows[1:]:
        rel, text = row.get("path"), row.get("orig_source")
        if _parts(rel) is None or not isinstance(text, str):
            return unclean(rel)
        if has_kscope_token(text.encode("utf-8"), file_label=rel):
            return None, None, (f"{rel!r}, which {main!r} includes, carries a __sass__, "
                                "__trace_diff__ or __ref__ block or a __trace__/__mark__ call, and the block trace "
                                f"rewrites only the target's main file: move it into {main!r}, or "
                                "trace scope 'parts'")
        dst = os.path.join(copy, *_parts(rel))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(text)
    if _parts(main) is None:
        return unclean(main)
    source_dir = os.path.join(copy, *_parts(main)[:-1])
    os.makedirs(source_dir, exist_ok=True)
    dirs = [os.path.normpath(os.path.join(copy, d))
            for d in tree_search_dirs(build if isinstance(build, dict)
                                      else recorded_build(cfg.data_dir, name))]
    return dirs, source_dir, None


def _parts(rel) -> Optional[List[str]]:
    """A clean relative path's components, or None."""
    parts = rel.split("/") if isinstance(rel, str) else []
    if not parts or rel.startswith("/") or any(p in ("", ".", "..") for p in parts):
        return None
    return parts


def run_kernel(cfg, *, name: str, kernel: str, src_path: str, arch: str,
               opts: dict, eff: dict, gpu_type: Optional[str],
               timeout: float, warp: Optional[int], workdir: str,
               nvcc_flags: Optional[List[str]], symbol: Optional[str],
               finalize_args=None, verify_execution=None,
               pack_groups=None, defines=None, artifact: Optional[dict] = None,
               build: Optional[dict] = None, plan_only: bool = False,
               copies: Optional[Dict[str, str]] = None, apply: Optional[dict] = None) -> dict:
    """Capture and diff one kernel -> ``blocktrace@1``, or ``ok: False`` in the refuser's words.
    ``artifact`` and ``build`` are what /api/trace bound under the build lock, so a build landing
    after it never changes the text both twins build from. ``apply``: the patch record of
    the working copy's inline-SASS apply (``active_apply``), whose exact preset the SASS twin takes
    (``own_apply``). ``copies``: the private copies
    the compiles read in place of a directory, ``{copy: the directory it copies}`` (the request's
    ``source_tree.*``), so a header read from a copy of the project is held to the rule as the
    project's own and named as such."""
    if any(key in eff for key in ("gpu_count", "multi_gpu")):
        return {"ok": False, "stage": "unsupported", "code": "block_trace_gpu_selection",
                "error": "block tracing does not yet support GPU selection; use source tracing"}
    from ..inline_sass import blocktrace

    src, label, why = user_source(cfg, name, src_path, artifact)
    if why is not None:
        return {"ok": False, "stage": "request", "error": why}
    includes, source_dir, why = tree_includes(cfg, name, src_path, workdir, artifact, build)
    if why is not None:
        return {"ok": False, "stage": "unsupported", "code": "block_outside_main", "error": why}
    # the person's directory: a single source's own, whose twins compile in the workdir, or a tree's
    # root, whose twins compile in this request's copy of it, written from the artifact's text
    copies = dict(copies or {})
    if source_dir:
        project_dir = os.path.realpath(os.path.join(cfg.workdir, name, "tree"))
        copies[os.path.join(workdir, "tree")] = project_dir
    else:
        project_dir = os.path.dirname(os.path.abspath(src_path))
    # the operation probes read builtins as the artifact's own split did
    from .run.trace import trace_split_flags
    builtin_reads = trace_split_flags(artifact)[0] if isinstance(artifact, dict) else False
    # the SASS twin builds in the preset this serve's inline_sass would use for a request naming none, after
    # an exact build that the author's own exact apply asks for first (blocktrace.build_sass_side)
    from . import sched_setting
    try:
        mode, mode_level = sched_setting.trace_level(getattr(cfg, "data_dir", None))
    except ValueError as e:
        return {"ok": False, "stage": "request", "code": "sched_mode", "error": str(e)}
    own = own_apply(apply, arch=arch, kernel=kernel, symbol=symbol)
    # the SASS twin's #NAME rows read what an inline SASS apply binds (docs/PLAN_DEFINES.md §4)
    sass_values = None
    from ..inline_sass.sass_defines import source_may_read_defines
    if source_may_read_defines(src):
        from .plan_build_defines import kernel_sass_values
        from .run import artifact_function_names
        sass_values, _planned = kernel_sass_values(cfg, name, artifact_function_names(cfg, name))
    return blocktrace.run_block_trace(
        src, kernel, arch=arch, file_label=label, sass_values=sass_values,
        workdir=workdir, grid=tuple(eff["grid"]), block=tuple(eff["block"]),
        smem=int(eff["smem"]), warp=warp, timeout=timeout, gpu_type=gpu_type,
        nvcc_flags=nvcc_flags, includes=includes or None, source_dir=source_dir,
        blocks=opts.get("blocks"),
        marks=opts.get("marks", True), iters=int(opts.get("iters") or 1),
        reference=opts.get("reference", True),
        sb_scope=opts.get("sb_scope"), dims=eff.get("dims"),
        finalize_args=finalize_args, verify_execution=verify_execution,
        symbol=symbol, cooperative=bool(eff.get("cooperative")), cluster=eff.get("cluster"),
        pack_groups=pack_groups, defines=defines, mode=mode, mode_level=mode_level,
        ops=opts.get("ops", True), split_builtin_reads=bool(builtin_reads),
        lines=tuple(opts["lines"]) if opts.get("lines") else None, plan_only=plan_only,
        project_dir=project_dir, copies=copies, own_apply=own)


def active_apply(patches: Optional[dict], base_sha: Optional[str]) -> Optional[dict]:
    """The patch record of the working copy's inline-SASS apply, the patch stack's top, when it patched
    ``base_sha``, the base cubin the trace judged, and its verification has not failed (passed, or pending
    under a deferred verify); else None. A block trace's twins build from the working copy's source,
    so this apply is the build the author runs."""
    from .run.gates import active_patch_id
    pid = active_patch_id(patches)
    rec = (patches.get("patches") or {}).get(str(pid)) if pid is not None else None
    if (not isinstance(rec, dict) or not base_sha or rec.get("base_cubin_sha256") != base_sha
            or rec.get("verification") not in ("passed", "pending")):
        return None
    return rec


def own_apply(apply: Optional[dict], *, arch: str, kernel: str,
              symbol: Optional[str] = None) -> Optional[dict]:
    """``{"exact": True, "unverified_schedule": its label or None, "copies": its block copies in the kernel}`` when
    ``apply`` is an inline-SASS apply that asked for exact and bound a block in the traced ``kernel`` (by its
    name, its ``symbol``, or a C++ symbol of that name), on an arch where exact has laws; else None, and the twin
    keeps the serve's preset as before. Exact ships the author's pinned words with no floor layer, so the
    twin builds in exact too and keeps below a floor only what ``blocktrace.twin_refusal`` allows, which holds
    the twin's copies of the blocks to the apply's (its bind report's instances). Below sm_90 exact ran only
    under force, which a twin never takes."""
    if not isinstance(apply, dict) or apply.get("kind") != "inline-sass":
        return None
    from ..inline_sass.errors import exact_refusal
    from ..inline_sass.syntax import EXACT_SCHED_MODE, canonical_mode
    if canonical_mode(apply.get("mode")) != EXACT_SCHED_MODE or exact_refusal(arch) is not None:
        return None
    report = apply.get("bind_report")
    copies = [i for i in (report.get("instances") if isinstance(report, dict) else None) or ()
              if isinstance(i, dict) and _names_kernel(i.get("function"), kernel, symbol)]
    if not copies:
        return None
    return {"exact": True, "unverified_schedule": apply.get("unverified_schedule") or None, "copies": copies}


def _names_kernel(function: Any, kernel: str, symbol: Optional[str]) -> bool:
    """``function``, a symbol in a cubin, is the traced kernel: its name, its symbol, or a C++ symbol of that name
    (blocktrace._mangled_function's rule)."""
    if not isinstance(function, str) or not function:
        return False
    return function in (kernel, symbol) or (bool(kernel) and function.startswith(f"_Z{len(kernel)}{kernel}"))


def _diff_summary(diff: dict) -> dict:
    """What a block trace's comparison found, as its reply and its stored record both say it."""
    s = diff.get("summary") or {}
    return {
        "identical": s.get("identical"),
        # identical over the kept firings only, when a side dropped some
        "complete": s.get("complete"),
        "partial": s.get("partial"),
        # never identical on different inputs
        "inputs": s.get("inputs"),
        "threads_compared": s.get("threads_compared"),
        "threads_diverged": s.get("threads_diverged"),
        "n_compared": s.get("n_compared"), "n_equal": s.get("n_equal"),
        "first_diff": s.get("first_diff"),
        # equal, differs or not compared: what every reader prints (trace.trace_verdict)
        "verdict": s.get("verdict"),
        **{key: diff[key] for key in ("l2_start", "warnings") if diff.get(key)},
        # records of lanes that EXITed, set aside past the EXIT: neither missing nor compared
        **({"exited": s["exited"], "after_exit": s.get("after_exit"), "exit_moved": s.get("exit_moved", 0)}
           if any((s.get("exited") or {}).values()) else {}),
    }


def persist(cfg, name: str, kernel: str, bt: dict, arch: str, eff: dict,
            version: dict, runner: str, persist_trace) -> dict:
    """Store both captures and the diff and build the response entry;
    ``persist_trace`` is passed in so this module has no cycle into run."""
    from .. import trace as trace_mod
    from ..json_indent import json_sanitize
    from .validate import _sanitize_name

    entry: Dict[str, Any] = {
        "kernel": kernel, "scope": "block",
        "points": len(bt.get("points") or []),
        "blocks": bt.get("blocks"), "traced_blocks": bt.get("traced_blocks"),
        "capture": bt.get("capture"), "reference": bt.get("reference"),
        "sass_build": bt.get("sass_build"),
        # an exact twin's own apply label: the trace is no more checked than the build
        **({"unverified_schedule": (bt.get("sass_build") or {})["unverified_schedule"]}
           if (bt.get("sass_build") or {}).get("unverified_schedule") else {}),
        "launch": {"grid": list(eff["grid"]), "block": list(eff["block"]),
                   "smem": int(eff["smem"]),
                   **({"cooperative": True} if eff.get("cooperative")
                      else {}),
                   **({"cluster": list(eff["cluster"])} if eff.get("cluster") else {})},
        "smem": int(eff["smem"]),
        "runner": runner,
        "sides": {},
    }
    # what each binder and __trace__ point captured on both sides, and whether
    # they agree (trace_view.points_table, capped)
    from ..trace_view import points_table
    entry["point_values"] = points_table(bt.get("points"), bt.get("sass"), bt.get("ref"),
                                         set_aside=((bt.get("diff") or {}).get("overlay") or {}).get("after_exit"))
    if bt.get("truncated"):
        entry["truncated"] = bt["truncated"]
    # the traced blocks whose SASS body may EXIT, and the lanes that did (blocktrace.exited_lanes)
    if bt.get("exits"):
        entry["exits"] = bt["exits"]
        sass = bt.get("sass") or {}
        exited = sass.get("exited") or []
        entry["exited"] = {"lanes": len(exited), "tids": [e["tid"] for e in exited[:64]]}
        unknown = (sass.get("firing") or {}).get("exited_unknown")
        if unknown:
            entry["exited"]["unknown"] = unknown
    # the L2 state each side started from, with a warning when not confirmed alike
    for key in ("l2_start", "warnings"):
        if bt.get(key):
            entry[key] = bt[key]
    diff = bt.get("diff")
    summary = _diff_summary(diff) if isinstance(diff, dict) else None
    for side in ("sass", "ref"):
        t = bt.get(side)
        if not isinstance(t, dict):
            continue
        # which program this is
        t["block_trace"] = {"side": side, "file": bt.get("file"),
                            "blocks": bt.get("traced_blocks"),
                            "capture": bt.get("capture")}
        # the record of what the two sides' comparison found, which trace_get answers after the reply is gone
        if side == "sass":
            t["block_comparison"] = {**(summary or {"identical": None}), "points": entry["point_values"]}
            # an exact twin's label, kept in the stored trace and its catalog row
            if entry.get("unverified_schedule"):
                t["block_trace"]["unverified_schedule"] = entry["unverified_schedule"]
        row = persist_trace(cfg, name, kernel, t, arch, eff["grid"],
                            eff["block"], version, runner)
        row["side"] = side
        entry["sides"][side] = row
    if isinstance(diff, dict):
        # one serialization, hashed and written (it embeds both traces)
        body = json.dumps(
            json_sanitize(diff), sort_keys=True,
            separators=(",", ":"), ensure_ascii=False,
            allow_nan=False).encode()
        sha = hashlib.sha256(body).hexdigest()[:10]
        fname = (f"{_sanitize_name(name)}__{_sanitize_name(kernel)}"
                 f".{sha}.btdiff.json")
        s = diff.get("summary") or {}
        sides = entry.get("sides") or {}
        from .. import captures
        fname = captures.publish_tdiff(cfg.data_dir, fname, body, {
            "name": f"{kernel} — SASS vs else reference",
            "a": kernel, "b": kernel,
            "kind": "block_trace", "artifact": name, "kernel": kernel,
            # the captures this diff describes, so an old run's marks never land on today's values
            "a_trace_id": (sides.get("sass") or {}).get("id"),
            "b_trace_id": (sides.get("ref") or {}).get("id"),
            "version_id": (sides.get("sass") or {}).get("version_id"),
            "blocks": bt.get("traced_blocks"),
            "identical": s.get("identical"),
            "complete": s.get("complete"),
            # the reasons a picker qualifies its mark with, as cli's rows
            "partial": s.get("partial"), "inputs": s.get("inputs"),
            "threads_diverged": s.get("threads_diverged"), "n_compared": s.get("n_compared"),
            "first_line": ((s.get("first_diff") or {}).get("line")
                           if s.get("first_diff") else None),
            "verdict": s.get("verdict"),
            # an exact twin's label, which a picker shows beside the diff
            **({"unverified_schedule": entry["unverified_schedule"]} if entry.get("unverified_schedule") else {}),
            "created_at": utc_stamp(),
        }, kernel=name)["file"]
        del body
        entry["diff"] = {"file": fname, **summary}
    else:
        entry["diff"] = None
    # a block trace that built no reference compared nothing, which is neither a pass nor a failure
    entry["verdict"] = (entry["diff"]["verdict"] if entry["diff"]
                        else trace_mod.trace_verdict(None, bt.get("reference")))
    return entry
