"""Analyze a saved build with nvcc time traces and ctadvisor, mirroring every
recorded source and flag; requests cannot supply code or flags."""
from __future__ import annotations

import json
import os
import subprocess
import time
from typing import List, Optional, Tuple

from .. import nvtools, requote, versions
from . import launch_spec
from .validate import (_OpConfig, _artifact_subdir, _checked_dir, _ms,
                       _req_name)
from .run import req400

_SCHEMA = "lineinfo-split/compile-advisor@1"
_NVCC_TIMEOUT_S = 300
_ADVISOR_TIMEOUT_S = 120
_ADVISOR_TEXT_CAP = 60_000
_TRACE_CAP = 32 * 1024 * 1024


def _phases_from_csv(csv_path: str) -> List[dict]:
    """nvcc ``--time`` CSV -> [{"tool", "ms"}] in file order."""
    out: List[dict] = []
    try:
        with open(csv_path) as f:
            for ln in f:
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) < 3 or parts[-1] != "ms":
                    continue
                try:
                    ms = float(parts[-2])
                except ValueError:
                    continue
                out.append({"tool": parts[1], "ms": round(ms, 1)})
    except OSError:
        pass
    return out


def _orphan_pindex_owner(cfg: _OpConfig, name: str) -> Optional[Tuple[str, str]]:
    """An index claim surviving a lost project document: refuse rather than compile standalone."""
    from .project2_store import PINDEX_SCHEMA
    from .project_ops import _projects_dir
    pdir = _projects_dir(cfg)
    try:
        entries = sorted(os.listdir(pdir))
    except OSError:
        return None
    rroot = os.path.realpath(pdir)
    for fn in entries:
        if not fn.endswith(".index.json"):
            continue
        fp = os.path.join(pdir, fn)
        if os.path.dirname(os.path.realpath(fp)) != rroot:
            continue                 # a planted symlink is not an index
        try:
            d = json.load(open(fp))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or d.get("schema") != PINDEX_SCHEMA:
            continue
        targets = d.get("targets")
        if not isinstance(targets, dict):
            continue      # one corrupt index must not 500 every request
        for tid, built in targets.items():
            if isinstance(built, dict) and built.get("artifact_name") == name:
                pid = d.get("project")
                if not isinstance(pid, str) or not pid:
                    pid = fn[:-len(".index.json")]
                return pid, tid
    return None


def _resolve_project(cfg: _OpConfig, name: str):
    """Scratch or project ownership; a missing claimed project never falls back to a main-only compile."""
    from .artifact_ops import _project_owner
    from .project2_store import _load_project2, _target_of

    owner = _project_owner(cfg, name)
    if owner is None:
        orphan = _orphan_pindex_owner(cfg, name)
        if orphan is None:
            return None, None
        pid, tid = orphan
        return None, (409, {
            "ok": False, "stage": "request", "name": name,
            "error": f"artifact '{name}' is owned by project '{pid}' "
                     f"(target '{tid}') but the project document is missing "
                     "or unreadable — restore the project (its index still "
                     "names this artifact); a standalone compile of the "
                     "main file alone would not see the project's other "
                     "files"})
    pid, tid = owner
    proj, perr = _load_project2(cfg, pid)
    if perr is not None:
        detail = perr[1].get("error") if isinstance(perr[1], dict) else perr[1]
        return None, (409, {
            "ok": False, "stage": "request", "name": name,
            "error": f"artifact '{name}' is owned by project '{pid}' "
                     f"(target '{tid}') but the project document did not "
                     f"load: {detail}"})
    target, terr = _target_of(proj, tid)
    if terr is not None:
        return None, (409, {
            "ok": False, "stage": "request", "name": name,
            "error": f"artifact '{name}' is owned by project '{pid}' but "
                     f"target '{tid}' is no longer in the project document"})
    return (pid, tid, proj, target), None


COMPILE_ADVISOR_KEYS = frozenset({"name", "trace"})


def _op_compile_advisor(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Advise on nvcc flags and compile settings for the artifact from its SASS and the serve's policy; nothing runs."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    want_trace = body.get("trace", True)
    if not isinstance(want_trace, bool):
        return req400("'trace' must be true (the device-time trace inline) or "
                       "false (its path and size only)")
    try:
        art = versions.read_artifact(cfg.data_dir, name)
    except FileNotFoundError:
        return 404, {"ok": False, "stage": "request", "code": "unknown_artifact",
                     "name": name,
                     "error": f"no artifact '{name}.json' in the data dir — "
                              "recompile the kernel first"}
    except (OSError, ValueError) as e:
        # unreadable state is not missing state; restart hints tell them apart
        return 404, {"ok": False, "stage": "request", "code": "artifact_unreadable",
                     "name": name,
                     "error": f"artifact '{name}.json' is unreadable: "
                              f"{type(e).__name__}: {e}"[:400]}
    if art.get("origin") == "import":
        from .import_ops import imported_refusal
        return imported_refusal(name, art.get("import") or {},
                                "the compile advisor (it recompiles the "
                                "stored source with nvcc)")
    arch = art.get("arch") or cfg.arch
    opt = art.get("ptxas_opt") or "-O3"

    owner, oerr = _resolve_project(cfg, name)
    if oerr is not None:
        return oerr

    # the analysis's scratch is a product of the kernel's sources, not its state: in the product
    # cache, so a delete confirmed meanwhile in another tab sees the kernel unchanged
    from .. import product_cache
    products = product_cache.owner_directory(cfg.workdir, name)
    if products is not None:
        os.makedirs(products, exist_ok=True)
        adir, derr = _checked_dir(products, "ctadvisor", "advisor directory", "the product cache")
    else:
        adir, derr = _artifact_subdir(cfg.workdir, name, "ctadvisor")
    if derr is not None:
        return req400(derr)
    trace = os.path.join(adir, "trace.json")
    csvf = os.path.join(adir, "time.csv")
    cub = os.path.join(adir, "src.cubin")
    for p in (trace, csvf):
        try:
            os.unlink(p)                  # --time APPENDS; never accumulate
        except OSError:
            pass

    src = art.get("orig_source")
    if owner is None and (not isinstance(src, str) or not src.strip()):
        return 409, {"ok": False, "stage": "request", "name": name,
                     "error": "the artifact carries no orig_source"}
    from .nvcc_policy import validate_flags
    from .project2_store import _effective_nvcc_flags
    try:
        eff = _effective_nvcc_flags(cfg, name)
    except ValueError as e:
        return 500, {"ok": False, "stage": "launch-spec-store",
                     "name": name, "error": str(e)}
    flags, ferr = validate_flags(eff, policy=cfg.nvcc_flags_policy,
                                 label="the effective NVCC flags")
    if ferr is not None:
        return 409, {"ok": False, "stage": "request", "name": name,
                     "error": ferr}
    # the build's flags as its command lines have them, each comma list one option per path, before any folder of
    # the advisor's own joins them (nvtools.split_search_lists)
    flags = nvtools.split_search_lists(flags)
    proj_info: dict = {}
    if owner is not None:
        pid, tid, proj, target = owner
        from ..pipeline import unsplit_compile_flags
        from .project2_store import _materialize_doc_tree
        tree, terr = _checked_dir(adir, "tree", "advisor source tree",
                                  "the advisor directory")
        if terr is not None:
            return req400(terr)
        cu, _tree, merr = _materialize_doc_tree(tree, proj, target)
        if merr is not None:
            return merr
        posted = {rel: f.get("content") for rel, f in proj["files"].items() if isinstance(f, dict)}
        # what the target's build compiles: every KernelScope token through the build's pre-pass
        from .inline_sass_build import built_tree
        built_tree(tree)
        main_rel = target["main"]
        # project arch: declared arch/GPU, built arch, then selected GPU
        from .validate import _validated_arch
        if proj.get("arch") or proj.get("gpu_type"):
            arch, aerr = _validated_arch(
                {"arch": proj.get("arch"), "gpu_type": proj.get("gpu_type")},
                cfg)
            if aerr is not None:
                return aerr
        elif isinstance(art.get("arch"), str) and art.get("arch"):
            arch = art["arch"]
        else:
            arch, aerr = _validated_arch({}, cfg)
            if aerr is not None:
                return aerr
        opt = "-O3"
        incs = []
        for d in (target.get("include_dirs") or ["."]):
            incs += ["-I", tree if d == "." else os.path.join(tree, d)]
        # the build's order (pipeline.unsplit_compile_flags): its include dirs, then the flags
        head = ([f"-arch={arch}", "-O3"] + incs
                + unsplit_compile_flags(flags, opt, None)
                + ["-lineinfo"])
        proj_info = {"project": pid, "target": tid, "main": main_rel}
    else:
        sc_extra = list(flags)
        files = art.get("files") or []
        if len(files) > 1 and all(isinstance(f.get("path"), str)
                                  and isinstance(f.get("orig_source"), str)
                                  for f in files):
            tree, terr = _checked_dir(adir, "tree", "advisor source tree",
                                      "the advisor directory")
            if terr is not None:
                return req400(terr)
            # what the build compiles: every KernelScope token through the build's pre-pass
            from .inline_sass_build import built_text
            for f in files:
                p = os.path.join(tree, f["path"])
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w") as fh:
                    fh.write(built_text(f["orig_source"], f["path"])
                             if f["path"].endswith(".cu") else f["orig_source"])
            main_rel = files[0]["path"]
            cu = os.path.join(tree, main_rel)
            posted = {f["path"]: f["orig_source"] for f in files}
            # the tree's recorded include dirs in their order (the root when it named none),
            # ahead of the flags, as the build searched
            from .buildmemo import recorded_build, tree_search_dirs
            incs = [x for d in tree_search_dirs(recorded_build(cfg.data_dir, name))
                    for x in ("-I", os.path.normpath(os.path.join(tree, d)))]
            head = [f"-arch={arch}", opt, *incs, *sc_extra, "-lineinfo"]
        else:
            from .inline_sass_build import built_text
            cu = os.path.join(adir, "src.cu")
            with open(cu, "w") as f:
                f.write(built_text(src, "src.cu"))
            main_rel, tree, posted = "src.cu", adir, {"src.cu": src}
            head = [f"-arch={arch}", opt, *sc_extra, "-lineinfo"]

    unsafe = nvtools.shell_live_path(cu, cub, trace, csvf)
    if unsafe is not None:
        return req400(unsafe)
    cmd = [nvtools.tool_path("nvcc"), *head, *nvtools.server_flags(), "-cubin", cu, "-o", cub,
           "--fdevice-time-trace", trace, "--time", csvf]
    try:
        # nvtools' group runner: a timeout kills cicc too, and the intermediates go with the run
        r = nvtools._run_group_cancellable(cmd, None, timeout=_NVCC_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return 504, {"ok": False, "stage": "compile", "name": name,
                     "error": f"nvcc exceeded {_NVCC_TIMEOUT_S}s",
                     **proj_info}
    if r.returncode != 0:
        if proj_info:
            summary = (f"the analysis compile of {main_rel} failed (project "
                       f"'{proj_info['project']}', target "
                       f"'{proj_info['target']}') — this compile mirrors "
                       "the target's own build (same file tree and nvcc "
                       "flags); nvcc stderr follows")
        else:
            summary = ("the analysis compile of the artifact's stored "
                       "source (src.cu) failed — nvcc stderr follows")
        # the line under each message from the stored text, never the pre-passed copy compiled here
        quote = requote.for_reader(cfg, posted, (tree,))
        return 200, {"ok": False, "stage": "compile", "name": name,
                     "schema": _SCHEMA, "error": summary,
                     "stderr": nvtools.clip_stderr(requote.requote(r.stderr, quote)), **proj_info}
    phases = _phases_from_csv(csvf)

    advisor: Optional[str] = None
    advisor_error: Optional[str] = None
    ct = nvtools.tool_path("ctadvisor")
    if os.path.isfile(trace) and os.path.isfile(ct):
        try:
            # ctadvisor writes tmpxft_* files as nvcc does
            a = nvtools._run_group_cancellable([ct, "--trace-file-path", trace], None,
                                               timeout=_ADVISOR_TIMEOUT_S)
            advisor = (a.stdout or "")[:_ADVISOR_TEXT_CAP]
            if a.returncode != 0:
                advisor_error = (a.stderr or "")[-2000:]
        except subprocess.TimeoutExpired:
            advisor_error = f"ctadvisor exceeded {_ADVISOR_TIMEOUT_S}s"
    elif not os.path.isfile(ct):
        advisor_error = "ctadvisor is not in this CUDA toolkit (13.x+)"

    trace_json: Optional[str] = None
    trace_bytes: Optional[int] = None
    try:
        if os.path.isfile(trace):
            trace_bytes = os.path.getsize(trace)
            if want_trace and trace_bytes <= _TRACE_CAP:
                with open(trace) as f:
                    trace_json = f.read()
    except OSError:
        pass
    traced = ({"trace": trace_json} if want_trace
              else {"trace_path": trace if trace_bytes is not None else None})

    return 200, {"ok": True, "schema": _SCHEMA, "name": name, "arch": arch,
                 "opt": opt, "phases": phases, "advisor": advisor,
                 "advisor_error": advisor_error, **traced,
                 "trace_bytes": trace_bytes,
                 "nvcc_argv": cmd[1:], "math": launch_spec.math_record(flags),
                 "elapsed_ms": _ms(t0),
                 # the pipeline ledger covers several compiles: labelled apart
                 "pipeline_last": _pipeline_last(cfg, name), **proj_info}


def _pipeline_last(cfg, name):
    """The newest pipeline ledger row, or None."""
    try:
        from .stage_ledger import load_stage_ledger
        rows = load_stage_ledger(cfg.workdir).get("entries") or []
        for e in reversed(rows):
            if (e.get("name") == name
                    and e.get("op") in ("recompile", "project_build")
                    and e.get("ok")):
                return {"op": e.get("op"), "t": e.get("t"),
                        "total_ms": e.get("total_ms"),
                        "ms": dict(e.get("ms") or {})}
    except Exception:
        pass
    return None
