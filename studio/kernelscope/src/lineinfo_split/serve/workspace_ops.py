"""Create or read an unbuilt project for the browser's local agent folder.

Only the browser writes local files. The persistent project is the source of
truth for its identity; the returned view contains no compiled instructions.
"""
from __future__ import annotations

import re

from .catalog_ops import _build_request_error, new_name_error
from .project_ops import _op_project_load, _op_project_save
from .project2_store import artifact_name
from .validate import refuse, unknown_keys

WORKSPACE_KEYS = frozenset({"id", "name", "files", "main", "function", "gpu_type"})
SCHEMA = "kscope-workspace@1"


def _reply(pid, doc):
    spec = (doc.get("extra") or {}).get("agent_workspace")
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        return refuse(409, "workspace", "not_workspace", "This project is not an agent workspace")
    target = spec["target"]
    main = next(t["main"] for t in doc["targets"] if t["id"] == target)
    files = {p: v["content"] if isinstance(v, dict) else v for p, v in doc["files"].items()}
    name = artifact_name(pid, target)
    manifest = dict(spec, project=pid, name=name, main=main, files=list(files),
                    gpu_type=doc.get("gpu_type"), plan="launch.toml")
    view = {"schema": "kscope-source-view@1", "unbuilt": True, "compiled": False,
            "kernel": doc["name"], "workspace": manifest, "functions": {}, "parts": [],
            "files": [{"path": p, "orig_source": files[p]} for p in [main] + [p for p in files if p != main]]}
    return 200, {"ok": True, "stage": "ready", "manifest": manifest,
                 "project": doc, "view": view}


def _op_agent_workspace(cfg, body):
    """Create without compiling, or read by id. Local permission belongs to the browser."""
    err = unknown_keys(body, WORKSPACE_KEYS, "agent_workspace")
    if err:
        return err
    if "id" in body:
        if set(body) != {"id"}:
            return refuse(400, "request", "bad_request", "Read with id alone; create with name")
        code, reply = _op_project_load(cfg, {"id": body["id"]})
        if not reply.get("ok"):
            return code, reply
        return _reply(body["id"], reply["project"])
    name = body.get("name")
    why = new_name_error(name)
    if why:
        return refuse(400, "request", "bad_name", why)
    fn = body.get("function", name)
    if not isinstance(fn, str) or not re.fullmatch(r"[A-Za-z_]\w*", fn, re.ASCII):
        return refuse(400, "request", "bad_function", "Use a CUDA entry name (letters, digits and underscore)")
    gpu = body.get("gpu_type")
    if not isinstance(gpu, str) or not gpu.strip():
        return refuse(400, "request", "gpu_required", "Choose the workspace GPU")
    main = body.get("main", name + ".cu")
    if not isinstance(main, str):
        return refuse(400, "request", "bad_main", "main must be a relative source path")
    files = body.get("files")
    if files is None:
        files = {main: f'extern "C" __global__ void {fn}(const float* x, float* y, int n) {{\n'
                       '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
                       '    if (i < n) y[i] = x[i];\n}\n'}
    if not isinstance(files, dict) or not files:
        return refuse(400, "request", "bad_files", "files must be a nonempty object")
    reserved = {"go", "kscope-workspace.json", "kscope-state.json", "kscope-extra.json", "kscope-history",
                "kscope-results", "launch.toml", "kscope-guide.md", "kscope-sass-reference.txt",
                "kscope-sass-atlas.md", "AGENTS.md", "CLAUDE.md", "GEMINI.md", "AGENT.md"}
    reserved_lower = {r.lower() for r in reserved}
    if any(str(p).split("/", 1)[0].lower() in reserved_lower for p in files):
        return refuse(400, "request", "reserved_file", "A source path collides with an agent workspace control file")
    err = _build_request_error(cfg, {"gpu_type": gpu, "main": main}, files)
    if err:
        return err
    doc = {"schema": "lineinfo-split/project@2", "name": name, "files": files,
           "targets": [{"id": "main", "main": main}], "gpu_type": gpu,
           "extra": {"agent_workspace": {"schema": SCHEMA, "target": "main", "function": fn}}}
    code, saved = _op_project_save(cfg, {"id": name, "project": doc, "expect_updated_ns": 0})
    if not saved.get("ok"):
        return code, saved
    code, loaded = _op_project_load(cfg, {"id": saved["id"]})
    if not loaded.get("ok"):
        return code, loaded
    return _reply(saved["id"], loaded["project"])
