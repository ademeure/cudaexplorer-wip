"""Program launch chains: steps share buffers and dispatch as one run_cubin item.
Buffers keep first-use seeds, only end-state outputs are judged, and unverified
schedules never read as pass."""
from __future__ import annotations

import base64
import hashlib
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from rsi_core import digest as _dg
from rsi_core import mcp as _mcp
from rsi_core import run_cubin_schema as _run_schema

from .validate import _OpConfig, _ms, refuse

PROGRAM_KEYS = frozenset({"gpu_type", "bench", "timeout", "buffers", "steps",
                          "expected", "versions", "description", "notes",
                          # plan_slow.ALLOW_KEY: each step's plan carries it (step_toml)
                          "allow_slow"})
STEP_KEYS = frozenset({"kernel", "grid", "block", "smem", "args"})
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_STEPS = 64
MAX_PROGRAM_BYTES = 1 << 20
_ITEM_KEYS = frozenset({"cubins", "func_names", "plan", "outputs", "n",
                        "eval_timeout_s", "benchmark", "cooperative"})
if not (_ITEM_KEYS <= _run_schema.MCP_ITEM_KEYS):
    raise RuntimeError(f"program_ops._ITEM_KEYS drifted outside run_cubin_schema.MCP_ITEM_KEYS: "
                       f"{sorted(_ITEM_KEYS - _run_schema.MCP_ITEM_KEYS)}")
_DTYPE_BYTES = {"float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
                "int64": 8, "uint64": 8, "int32": 4, "uint32": 4,
                "int16": 2, "uint16": 2, "int8": 1, "uint8": 1, "bool": 1}


def _bad(msg: str, code: str = "bad_program") -> Tuple[int, dict]:
    return refuse(400, "request", code, msg)


def programs_dir(cfg: _OpConfig, pid: str, create: bool = False):
    """``projects/<pid>.programs``, made only when ``create`` (a program save): a read of a
    project with no program yet leaves its projects directory as it was."""
    from .project_ops import _projects_dir
    from .validate import _checked_dir
    return _checked_dir(_projects_dir(cfg), f"{pid}.programs",
                        "program directory", "the projects directory",
                        create=create)


def step_dir(cfg: _OpConfig, pid: str, name: str, create: bool = False):
    from .validate import _checked_dir
    d, err = programs_dir(cfg, pid, create=create)
    if err is not None:
        return None, err
    return _checked_dir(d, name, "program step directory",
                        "the program directory", create=create)


def step_ref(pid: str, tid: str, name: str, step: int) -> dict:
    return {"project": pid, "target": tid, "program": name, "step": step}


def plan_dir_for_ref(cfg: _OpConfig, ref: dict):
    from .project_ops import _ID_RE
    pid, tid = ref.get("project"), ref.get("target")
    name, step = ref.get("program"), ref.get("step")
    bad = [k for k, ok in (
        ("project", isinstance(pid, str) and _ID_RE.match(pid)),
        ("target", isinstance(tid, str) and _ID_RE.match(tid)),
        ("program", isinstance(name, str) and _NAME_RE.match(name)),
        ("step", isinstance(step, int) and not isinstance(step, bool)
         and 0 <= step < MAX_STEPS)) if not ok]
    if bad:
        return None, None, _bad(
            "'plan' {project, target, program, step} names no program step: "
            + ", ".join(f"'{k}' is " + ("missing" if ref.get(k) is None
                                       else f"not valid ({ref.get(k)!r})")
                        for k in bad))
    from .project2_store import unknown_project
    missing = unknown_project(cfg, pid)
    if missing is not None and not os.path.lexists(os.path.join(
            cfg.data_dir, "projects", f"{pid}.programs")):
        return None, None, missing
    d, err = step_dir(cfg, pid, name, create=False)
    if err is not None:
        return None, None, (200, {"ok": False, "stage": "persist", "error": err})
    if not os.path.isdir(d):
        return None, None, None             # no such program: no step plan
    return d, (lambda _fn: f"s{step}"), None


def resolve_step_ref(cfg: _OpConfig, pid: str, ref: dict, *, migrate=True):
    """The program step ``ref`` names -> ``(ref, step, None)`` or a refusal last. ``migrate`` False
    only reads the project document (project2_store._load_project2)."""
    from .project2_store import _load_project2
    extra = sorted(set(ref) - {"project", "target", "program", "step"})
    if extra:
        return None, None, _bad(f"'plan' names a program step with project, "
                                f"program, step (target optional); unknown "
                                f"key(s) {extra}")
    if ref.get("project", pid) != pid:
        return None, None, _bad(f"'plan.project' is {ref.get('project')!r}, but "
                                f"this run is project {pid!r}: a program step "
                                "runs its own project's kernel")
    name = ref.get("program")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        return None, None, _bad("'plan.program' must be a program name "
                                f"(got {name!r}); plan {{project: {pid!r}}} "
                                "lists them")
    proj, err = _load_project2(cfg, pid, migrate=migrate)
    if err is not None:
        return None, None, err
    d, derr = programs_dir(cfg, pid)
    if derr is not None:
        return None, None, (200, {"ok": False, "stage": "persist", "error": derr})
    text, bad = read_confined(d, os.path.join(d, f"{name}.toml"))
    if bad is not None:
        return None, None, bad
    if text is None:
        return None, None, _no_program(cfg, pid, name, migrate=migrate)
    doc, why = parse_program(text, proj)
    if why is not None:
        return None, None, (400, {"ok": False, "stage": "parse",
                                  "code": "bad_program", "error": why})
    n = len(doc["steps"])
    step = ref.get("step")
    if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step < n:
        return None, None, _bad(
            f"'plan.step' must be a step index of program {name!r}, 0..{n - 1} "
            f"(got {step!r}; it has {n} steps: "
            + ", ".join(f"{i} {st['kernel']}" for i, st in enumerate(doc["steps"]))
            + ")")
    st = doc["steps"][step]
    tid = ref.get("target")
    if tid is not None and tid != st["tid"]:
        return None, None, _bad(
            f"'plan.target' is {tid!r}, but step {step} of program {name!r} "
            f"runs {st['kernel']} (target {st['tid']!r}): drop 'target', the "
            "step names it")
    return (step_ref(pid, st["tid"], name, step),
            {"doc": doc, "i": step, "name": name, "proj": proj}, None)


def step_inputs_note(cfg: _OpConfig, pid: str, step: dict) -> Optional[str]:
    """Step-alone inputs use declared fills, not earlier steps. Unknown or stale signatures count as writes."""
    from ..abi import const_pointee
    from .project2_store import _load_pindex, revision_of
    from .project2_launch import _resolve_pindex_entry
    doc, i, name = step["doc"], step["i"], step["name"]
    mine = {v["buf"] for v in doc["steps"][i]["args"].values() if isinstance(v, dict)}
    if not mine or i == 0:
        return None
    targets = _load_pindex(cfg, pid).get("targets") or {}
    rev = revision_of(step["proj"])
    writers: Dict[str, list] = {}
    for j in range(i):
        st = doc["steps"][j]
        built = targets.get(st["tid"]) or {}
        row, _why = _resolve_pindex_entry(
            built.get("entries") or [] if built.get("built_revision") == rev
            else [], st["function"])
        types = dict(zip((row or {}).get("param_names") or [],
                         (row or {}).get("params") or []))
        for pn, v in st["args"].items():
            if isinstance(v, dict) and v["buf"] in mine \
                    and const_pointee(types.get(pn)) is not True:
                writers.setdefault(v["buf"], []).append(f"step {j} ({st['kernel']})")
    if not writers:
        return None
    said = "; ".join(
        f"{b!r} (declared fill {str(doc['buffers'][b].get('fill'))!r}) is written "
        f"by {' and '.join(w)}" for b, w in writers.items())
    return (f"this run of step {i} alone starts from the program's declared "
            f"fills, not from what earlier steps write: {said}, before step {i} "
            f"in program {name!r}. Its time and outputs are for those fills. "
            "For the step's time on the chain's real inputs, run two programs "
            "that end one step apart and subtract their chain times")


def _dims3(v, what: str):
    if isinstance(v, int) and not isinstance(v, bool):
        v = [v]
    if not (isinstance(v, list) and 1 <= len(v) <= 3 and all(
            isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in v)):
        raise ValueError(f"{what} must be 1-3 positive ints, got {v!r}")
    return list(v) + [1] * (3 - len(v))


# the merged item's steps share outputs and drop their probe roles, and it keeps only each step's
# first cubin (_merge_items), so a program's bench, its own or a request's, takes no span and no
# pre-phase
PROGRAM_SPAN_WHY = ("bench.span and bench.pre time one kernel, and a program times its steps "
                    "together: time a step's kernel with run")


def _program_bench_refusal(bench) -> bool:
    return isinstance(bench, dict) and ("span" in bench or "pre" in bench)


def parse_program(text: str, proj: dict) -> Tuple[Optional[dict], Optional[str]]:
    import tomllib
    from .project2_store import _target_of
    from .project2_launch import _split_fid
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        return None, f"not TOML: {e}"
    extra = sorted(set(raw) - PROGRAM_KEYS)
    if extra:
        return None, (f"unknown program key(s) {extra}; a program takes "
                      f"{sorted(PROGRAM_KEYS)}")
    allow_slow = raw.get("allow_slow", False)
    if not isinstance(allow_slow, bool):
        return None, ("allow_slow must be true or false: true turns the plan check's slow_plan refusal of a step "
                      "into a warning, and each step's plan carries it")
    buffers = raw.get("buffers") or {}
    if not isinstance(buffers, dict):
        return None, "[buffers] must be a table {name: fill}"
    for bn, fill in buffers.items():
        if not _NAME_RE.match(bn):
            return None, f"buffer name {bn!r} is not an identifier"
        if not isinstance(fill, dict) or "fill" not in fill:
            return None, (f"buffer {bn!r} must be a fill table, e.g. "
                          '{ fill = "rand", n = 4096 } (help {topic: "fills"} lists '
                          "every fill and its keys)")
    steps = raw.get("steps")
    if not isinstance(steps, list) or not steps:
        return None, "a program needs [[steps]]: one table per launch, in order"
    if len(steps) > MAX_STEPS:
        return None, f"{len(steps)} steps; a program holds at most {MAX_STEPS}"
    out_steps = []
    for i, st in enumerate(steps):
        where = f"steps[{i}]"
        if not isinstance(st, dict):
            return None, f"{where} must be a table"
        extra = sorted(set(st) - STEP_KEYS)
        if extra:
            return None, f"{where}: unknown key(s) {extra}; a step takes {sorted(STEP_KEYS)}"
        kern = st.get("kernel")
        if not isinstance(kern, str) or "::" not in kern:
            return None, (f"{where}.kernel must name 'target::function' "
                          f"(got {kern!r})")
        tid_hint, function = _split_fid(proj, kern, None)
        target, err = _target_of(proj, tid_hint)
        if err is not None:
            return None, f"{where}.kernel {kern!r}: {err[1].get('error')}"
        try:
            grid = _dims3(st.get("grid"), f"{where}.grid")
            block = _dims3(st.get("block"), f"{where}.block")
        except ValueError as e:
            return None, str(e)
        smem = st.get("smem", 0)
        if isinstance(smem, bool) or not isinstance(smem, int) or smem < 0:
            return None, f"{where}.smem must be a byte count"
        args = st.get("args") or {}
        if not isinstance(args, dict):
            return None, f"{where}.args must be a table {{param: value}}"
        for pn, v in args.items():
            if isinstance(v, dict):
                if set(v) != {"buf"} or v["buf"] not in buffers:
                    return None, (f"{where}.args.{pn}: a buffer is "
                                  f"{{ buf = \"<a [buffers] name>\" }} (got {v!r})")
            elif isinstance(v, bool) or not isinstance(v, (int, float)):
                return None, (f"{where}.args.{pn}: a scalar is a number; a "
                              "buffer is { buf = \"name\" }")
        out_steps.append({"kernel": kern, "tid": target["id"],
                          "function": function, "grid": grid, "block": block,
                          "smem": smem, "args": args})
    expected = raw.get("expected") or {}
    if not isinstance(expected, dict):
        return None, "[expected] must be a table {buffer: { sha256 = ... }}"
    exp = {}
    for bn, e in expected.items():
        if bn not in buffers:
            return None, f"[expected] {bn!r} is not a [buffers] name"
        sha = e.get("sha256") if isinstance(e, dict) else None
        if set(e if isinstance(e, dict) else {}) != {"sha256"} \
                or not isinstance(sha, str) or not _SHA_RE.match(sha.lower()):
            return None, (f"[expected] {bn!r} must be {{ sha256 = \"<64 hex>\" }}: "
                          "a program is judged on its end state, byte for byte")
        exp[bn] = sha.lower()
    versions = raw.get("versions") or {}
    if not isinstance(versions, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in versions.items()):
        return None, "[versions] must be {target: version id} (the compare baseline)"
    tids = {s["tid"] for s in out_steps}
    for t in versions:
        if t not in tids:
            return None, f"[versions] {t!r} is no target a step launches"
    gt = raw.get("gpu_type")
    if gt is not None and not isinstance(gt, str):
        return None, "gpu_type must be a string"
    bench = raw.get("bench")
    if bench is not None and not isinstance(bench, (bool, dict)):
        return None, "bench must be true/false or a table"
    # bench.timed = false keeps the table for a timed run and leaves a plain run untimed, as in a launch plan
    #; the table a run sends never holds it
    timed = True
    if isinstance(bench, dict) and "timed" in bench:
        timed = bench["timed"]
        if not isinstance(timed, bool):
            return None, "bench.timed must be true or false"
        bench = {k: v for k, v in bench.items() if k != "timed"} or True
    if _program_bench_refusal(bench):
        return None, PROGRAM_SPAN_WHY
    timeout = raw.get("timeout")
    if timeout is not None and (isinstance(timeout, bool)
                                or not isinstance(timeout, (int, float))):
        return None, "timeout must be seconds"
    return {"buffers": buffers, "steps": out_steps, "expected": exp,
            "versions": versions, "gpu_type": gt, "bench": bench, "bench_timed": timed,
            "timeout": timeout, "allow_slow": allow_slow}, None


def step_toml(doc: dict, i: int, name: str, program_sha: str = "") -> str:
    from .plan_render import _toml_key, toml_value
    st = doc["steps"][i]
    lines = [f"# generated from program {name!r}, step {i} ({st['kernel']}):",
             f"# program sha256 {program_sha}; edit the program, not this file",
             f"grid = {toml_value(st['grid'])}",
             f"block = {toml_value(st['block'])}",
             f"smem = {int(st['smem'])}", *(["allow_slow = true"] if doc.get("allow_slow") else []),
             "", "[args]"]
    for pn, v in st["args"].items():
        val = doc["buffers"][v["buf"]] if isinstance(v, dict) else v
        lines.append(f"{_toml_key(pn)} = {toml_value(val)}")
    return "\n".join(lines) + "\n"


def _symlink_refusal(path: str) -> Tuple[int, dict]:
    return refuse(409, "persist", "program_symlink",
                  f"{os.path.basename(path)} is a symlink; save the program "
                  "again (plan {project, program, source})")


def read_confined(root: str, path: str):
    """Read once with O_NOFOLLOW and verify the opened fd remains under the fixed root; absent files return None."""
    import stat
    from ..nofollow import SymlinkRefused, open_nofollow
    base = os.path.join(os.path.realpath(os.path.dirname(root)),
                        os.path.basename(root))
    try:
        fd = open_nofollow(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                           | getattr(os, "O_CLOEXEC", 0))
    except SymlinkRefused:
        return None, _symlink_refusal(path)
    except FileNotFoundError:
        return None, None
    except OSError as e:
        return None, refuse(500, "persist", "program_unreadable",
                            f"{os.path.basename(path)}: {e.strerror}")
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            return None, _symlink_refusal(path)
        if os.path.exists("/proc/self/fd"):
            real = os.path.realpath(f"/proc/self/fd/{f.fileno()}")
            if not real.startswith(base + os.sep):
                return None, _symlink_refusal(path)
        if st.st_size > MAX_PROGRAM_BYTES:
            return None, refuse(413, "persist", "program_too_large",
                                f"{os.path.basename(path)} is {st.st_size} bytes; "
                                f"a program file holds at most {MAX_PROGRAM_BYTES}")
        try:
            return f.read().decode("utf-8"), None
        except UnicodeDecodeError:
            return None, refuse(500, "persist", "program_unreadable",
                                f"{os.path.basename(path)} is not UTF-8")


def check_steps(cfg: _OpConfig, pid: str, name: str, text: str, doc: dict):
    sd, derr = step_dir(cfg, pid, name)
    if derr is not None:
        return 200, {"ok": False, "stage": "persist", "error": derr}
    for i in range(len(doc["steps"])):
        got, bad = read_confined(sd, os.path.join(sd, f"s{i}.toml"))
        if bad is not None:
            return bad
        if got != step_toml(doc, i, name, _text_sha(text)):
            return refuse(409, "plan", "program_stale",
                          f"step {i}'s generated plan is not the one program "
                          f"{name!r} makes now (an interrupted or concurrent "
                          "save, or a hand edit): re-save the program "
                          "(plan {project, program, source})")
    return None


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def list_programs(cfg: _OpConfig, pid: str, proj: dict):
    d, derr = programs_dir(cfg, pid)
    if derr is not None:
        return None, (200, {"ok": False, "stage": "persist", "error": derr})
    rows = []
    for fn in sorted(os.listdir(d) if os.path.isdir(d) else ()):
        stem, ext = os.path.splitext(fn)
        if ext != ".toml" or not _NAME_RE.match(stem):
            continue
        text, bad = read_confined(d, os.path.join(d, fn))
        if bad is not None or text is None:
            rows.append({"name": stem, "broken": (bad[1] or {}).get("error")
                         if bad is not None else "unreadable"})
            continue
        doc, why = parse_program(text, proj)
        rows.append({"name": stem, "broken": why} if why
                    else {"name": stem, "steps": len(doc["steps"])})
    return rows, None


def _no_program(cfg: _OpConfig, pid: str, name: str, *, migrate=True) -> Tuple[int, dict]:
    from .project2_store import _load_project2
    proj, _err = _load_project2(cfg, pid, migrate=migrate)
    rows, _bad = list_programs(cfg, pid, proj) if proj is not None else ([], None)
    have = [r["name"] for r in rows or []]
    return 404, {"ok": False, "stage": "request", "code": "no_program",
                 "error": f"project {pid!r} has no program {name!r}",
                 "hint": (f"its programs: {', '.join(have)}; " if have else
                          "it has no program yet; ")
                 + "plan {project, program, source: <toml>} saves one (help "
                   "{topic: \"loop\"} shows one)",
                 **({"programs": have} if have else {})}


def op_list_programs(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """``plan {project}``: the project's programs, with their step counts."""
    t0 = time.monotonic()
    from .project2_store import _load_project2
    pid = body.get("project")
    proj, err = _load_project2(cfg, pid)
    if err is not None:
        return err
    rows, bad = list_programs(cfg, pid, proj)
    if bad is not None:
        return bad
    return 200, {"ok": True, "stage": "done", "project": pid, "programs": rows,
                 "next": ("plan {project, program} reads one; " if rows else "")
                 + "plan {project, program, source: <toml>} saves one; plan "
                   "{project, target, function} is one kernel's launch plan",
                 "elapsed_ms": _ms(t0)}


def _program_name(body: dict):
    name = body.get("program")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        return None, _bad("'program' must be a program name (an identifier)")
    return name, None


def op_plan_program(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """``plan {project, program[, source]}``: read or save a program plan."""
    t0 = time.monotonic()
    from .project2_store import _load_project2
    from .plan_files import PLAN_SUBJECT_KEYS
    # A client that sends the other plan forms' subject keys by default sends them null: no
    # subject but the project's program, so a null is nothing to refuse.
    body = {k: v for k, v in body.items()
            if not (v is None and k in PLAN_SUBJECT_KEYS and k != "project")}
    subject = sorted(k for k in body if k in PLAN_SUBJECT_KEYS and k != "project")
    if subject:
        return refuse(400, "request", "unknown_key",
                      f"plan {{program}}: {subject} name a kernel's plan; a program plan is "
                      "named by 'project' and 'program' alone (send them null or leave them out)")
    bad = sorted(set(body) - {"project", "program", "source"}
                 - {k for k in body if str(k).startswith("_")})
    if bad:
        return refuse(400, "request", "unknown_key",
                      f"plan {{program}}: unknown key(s) {bad}; it takes "
                      "project, program, source")
    pid = body.get("project")
    proj, err = _load_project2(cfg, pid)
    if err is not None:
        return err
    name, err = _program_name(body)
    if err is not None:
        return err
    d, derr = programs_dir(cfg, pid)
    if derr is not None:
        return 200, {"ok": False, "stage": "persist", "error": derr}
    path = os.path.join(d, f"{name}.toml")
    src = body.get("source")
    if src is None:
        text, bad = read_confined(d, path)
        if bad is not None:
            return bad
        if text is None:
            return _no_program(cfg, pid, name)
        doc, why = parse_program(text, proj)
        return 200, {"ok": True, "stage": "done", "project": pid,
                     "program": name, "source": text, "format": "toml",
                     **({"broken": why} if why else
                        {"steps": [s["kernel"] for s in doc["steps"]],
                         "buffers": sorted(doc["buffers"])}),
                     "elapsed_ms": _ms(t0)}
    if not isinstance(src, str):
        return _bad("'source' must be the program's TOML text")
    if len(src.encode("utf-8")) > MAX_PROGRAM_BYTES:
        return refuse(413, "request", "program_too_large",
                      f"the program is {len(src.encode('utf-8'))} bytes; at most "
                      f"{MAX_PROGRAM_BYTES}")
    doc, why = parse_program(src, proj)
    if why is not None:
        return 400, {"ok": False, "stage": "parse", "code": "bad_program",
                     "error": why, "project": pid, "program": name}
    sd, derr = step_dir(cfg, pid, name, create=True)
    if derr is not None:
        return 200, {"ok": False, "stage": "persist", "error": derr}
    from .plan_files import eval_lock as _eval_lock, write_text as _write_text
    sha = _text_sha(src)
    with _eval_lock(d, f"program-{name}"):
        keep = {f"s{i}" for i in range(len(doc["steps"]))}
        for fn in os.listdir(sd):
            stem = fn.split(".", 1)[0]
            if re.fullmatch(r"s\d+", stem) and stem not in keep:
                try:
                    os.unlink(os.path.join(sd, fn))
                except OSError:
                    pass
        for i in range(len(doc["steps"])):
            _write_text(os.path.join(sd, f"s{i}.toml"), step_toml(doc, i, name, sha))
        _write_text(path, src)
        # Saving evaluates built targets only; stale targets remain unchecked.
        evals, unchecked, refusal = _evaluate_steps(cfg, pid, proj, name, doc)
    head = {"saved": True, "project": pid, "program": name,
            "steps": [s["kernel"] for s in doc["steps"]],
            "buffers": sorted(doc["buffers"]), "eval": evals}
    if unchecked:
        head["unchecked"] = unchecked
        head["note"] = ("steps whose target needs a build are not checked "
                        "yet: project_run builds them and checks them first")
    if refusal is not None:
        code, p = refusal
        return code, {**p, **head, "broken": True,
                      "next": "fix the program and save it again; "
                              "project_run refuses the same way until then",
                      "elapsed_ms": _ms(t0)}
    return 200, {"ok": True, "stage": "done", **head,
                 "next": f"project_run {{id: {pid!r}, program: {name!r}}} "
                         "builds what is stale, evaluates each step and runs "
                         "the chain as one item",
                 "elapsed_ms": _ms(t0)}


def _step_refusal(code: int, p, i: int, st: dict):
    out = dict(p or {})
    out.setdefault("ok", False)
    out["step"] = i
    out["kernel"] = st["kernel"]
    out["error"] = f"step {i} ({st['kernel']}): {out.get('error')}"
    return code if code != 200 else 400, out


def _evaluate_steps(cfg: _OpConfig, pid: str, proj: dict, name: str, doc: dict):
    """Evaluate built steps through plan_for_launch; report stale targets without building, stop at the first refusal."""
    from . import plan_lookup
    from .project2_store import _load_pindex, artifact_name
    from .project2_launch import _resolve_pindex_entry
    evals: list = []
    unchecked: list = []
    stale: Dict[str, Optional[str]] = {}
    gt = doc["gpu_type"] if doc["gpu_type"] is not None else proj.get("gpu_type")
    for i, st in enumerate(doc["steps"]):
        tid = st["tid"]
        if tid not in stale:
            bad = _ensure_built(cfg, pid, proj, tid, gt, True)
            stale[tid] = None if bad is None else (
                (bad[1] or {}).get("error") or "it cannot be built here")
        if stale[tid] is not None:
            unchecked.append({"step": i, "kernel": st["kernel"],
                              "why": stale[tid]})
            evals.append({"step": i, "kernel": st["kernel"], "checked": False})
            continue
        built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
        row, why = _resolve_pindex_entry(built.get("entries") or [],
                                         st["function"])
        if row is None:
            return evals, unchecked, _step_refusal(
                400, {"ok": False, "stage": "run", "error": why,
                      "project": pid, "target": tid}, i, st)
        symbol = row.get("symbol") or st["function"]
        _r, _d, refusal, _info = plan_lookup.plan_for_launch(
            cfg, artifact_name(pid, tid), symbol,
            step_ref(pid, tid, name, i), evaluate=plan_lookup.EVALUATE_ANNOUNCED)
        if refusal is not None:
            return evals, unchecked, _step_refusal(*refusal, i, st)
        evals.append({"step": i, "kernel": st["kernel"], "checked": True})
    return evals, unchecked, None


def _ensure_built(cfg: _OpConfig, pid: str, proj: dict, tid: str,
                  gpu_type, dry: bool):
    from .project2 import _build_target, _needs_build
    from .project2_store import (_effective_nvcc_flags, _effective_unroll, _load_pindex, _target_of,
                                 artifact_name, revision_of)
    from .validate import _validated_arch
    target, err = _target_of(proj, tid)
    if err is not None:
        return err
    name = artifact_name(pid, tid)
    built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
    gt0 = gpu_type if gpu_type is not None else proj.get("gpu_type")
    # with no GPU named, the install's default GPU, where the program runs; never the arch the
    # target last built for
    want_arch, bad = _validated_arch({"arch": None, "gpu_type": gt0}, cfg)
    if bad is not None:
        return bad
    try:
        flags, unroll = _effective_nvcc_flags(cfg, name), _effective_unroll(cfg, name)
    except ValueError as e:
        return 500, {"ok": False, "stage": "launch-spec-store", "error": str(e)}
    why = _needs_build(cfg, name, built, revision_of(proj), want_arch, flags, unroll)
    if why is None:
        return None
    if dry:
        return 200, {"ok": False, "stage": "preview", "code": "needs_build",
                     "project": pid, "target": tid,
                     "error": f"target {tid!r} needs a build ({why}) — a dry "
                              "run compiles nothing; run the program (or "
                              "project_build) first"}
    code, bp = _build_target(cfg, pid, proj, target,
                             {"gpu_type": gt0} if gt0 is not None else {})
    if not bp.get("ok"):
        return code, dict(bp, stage=bp.get("stage", "build"), target=tid)
    return None


def _spec_bytes(spec):
    if not isinstance(spec, str) or ";n=" not in spec:
        return None
    dt, _, n = spec.partition(";n=")
    try:
        return _DTYPE_BYTES[dt.strip()] * int(n)
    except (KeyError, ValueError):
        return None


def _export_step(cfg, pid: str, name: str, i: int, st: dict, *, gpu_type,
                 bench, timeout, share: bool):
    """Step ``i``'s item, through run's dry_run "submit". ``share``: the program's items go to an
    agent, so its staged blobs are named by shared copies; a program run keeps them its own."""
    from . import launch_request_ops
    from .project2 import project_run
    body = {"id": pid, "function": st["kernel"], "dry_run": "submit",
            "plan": step_ref(pid, st["tid"], name, i)}
    if gpu_type is not None:
        body["gpu_type"] = gpu_type
    if bench and i == 0:
        body["bench"] = bench
    if timeout is not None:
        body["timeout"] = timeout
    token = launch_request_ops.SUBMIT_SHARES.set(share)
    try:
        code, p = project_run(cfg, body)
    finally:
        launch_request_ops.SUBMIT_SHARES.reset(token)
    if not isinstance(p, dict) or not p.get("ok"):
        return None, _step_refusal(code, p, i, st)
    return p, None


def merge(doc: dict, exports: List[dict]):
    """Merge ordered kernel items; return item/layout or refusal. First-use buffer and target/function identities own wire indices."""
    if not doc["steps"] or len(exports) != len(doc["steps"]):
        return None, None, _bad(
            f"the program needs {len(doc['steps'])} exported step(s), "
            f"got {len(exports)}", "program_steps_missing")
    # Insertion order owns wire indices; never reconstruct identity from parallel lists.
    buffers = {}
    slots = {}
    plan_steps = []
    n_max, t_max = 1, None
    bench = None
    for i, (st, p) in enumerate(zip(doc["steps"], exports)):
        item = p["submit"]["items"][0]
        extra = sorted(set(item) - _ITEM_KEYS)
        if extra:
            return None, None, _bad(
                f"step {i} ({st['kernel']}): its item carries {extra}, which a "
                "program cannot merge yet", "program_unsupported")
        meta = p.get("params") or []
        [pstep] = item["plan"]["steps"]
        params = pstep.get("params") or []
        if len(params) != len(meta):
            return None, None, _bad(
                f"step {i} ({st['kernel']}): its launch is not one parameter "
                "per kernel argument (packs, tensor maps or imported "
                "parameter bytes), which a program cannot merge yet",
                "program_unsupported")
        raw = base64.b64decode(item["cubins"][0], validate=True)
        fn = item["func_names"][0]
        # Target/function identity is distinct even when two targets have equal bytes.
        key = (st["tid"], fn)
        if key not in slots:
            slots[key] = {"index": len(slots), "cubin": (raw, fn),
                          "target": st["tid"], "function": fn,
                          "patch_id": p.get("patch_id") or 0}
        elif slots[key]["cubin"][0] != raw:
            return None, None, _bad(
                f"step {i} ({st['kernel']}): the kernel changed between "
                "exports; no program was merged", "program_build_changed")
        ki = slots[key]["index"]
        new_params = []
        for pi, prm in enumerate(params):
            if "scalar" in prm:
                pname = (meta[pi] or {}).get("name")
                if pname not in st["args"]:
                    return None, None, _bad(
                        f"step {i} ({st['kernel']}): scalar {pname!r} is not "
                        "bound in the step's args; a program states every "
                        "scalar", "program_unbound")
                new_params.append(prm)
                continue
            if prm.get("ptr") != "output" or prm.get("offset"):
                return None, None, _bad(
                    f"step {i} ({st['kernel']}): parameter {pi} is "
                    f"{prm!r}, which a program cannot merge yet",
                    "program_unsupported")
            pname = (meta[pi] or {}).get("name")
            bound = st["args"].get(pname)
            bname = bound["buf"] if isinstance(bound, dict) else f"s{i}.{pname}"
            o = dict(item["outputs"][prm["idx"]])
            nb = _spec_bytes(o.get("spec"))
            seed = o.get("seed")
            if isinstance(seed, dict) and ("buffer" in seed or seed.get("fill") in (
                    "page_side", "side_hash")):
                return None, None, _bad(
                    f"step {i} ({st['kernel']}): {pname!r} is seeded with a "
                    "table that names another output (page_side / side_hash), "
                    "which a program cannot renumber yet", "program_unsupported")
            # An input role survives only when every binding kernel declares a const pointer.
            reads_only = o.pop("role", None) == "input"
            if bname not in buffers:
                o.pop("expected", None)
                o["return"] = {"mode": "none"}      # judged by sha256
                buffers[bname] = {"index": len(buffers), "output": o,
                                  "bytes": nb, "read_only": reads_only}
            buf = buffers[bname]
            if nb is not None and buf["bytes"] is not None and nb != buf["bytes"]:
                return None, None, _bad(
                    f"step {i} ({st['kernel']}): {pname!r} sees buffer "
                    f"{bname!r} as {o.get('spec')} ({nb} bytes); an earlier "
                    f"step sized it {buf['bytes']} bytes", "program_buffer_size")
            buf["read_only"] = buf["read_only"] and reads_only
            new_params.append({"ptr": "output", "idx": buf["index"]})
        step = {k: v for k, v in pstep.items() if k not in ("kernel", "params")}
        step.update(kernel=ki, params=new_params, clear_outputs=False)
        if item.get("cooperative"):
            step["cooperative"] = True
        plan_steps.append(step)
        n_max = max(n_max, int(item.get("n") or 1))
        if item.get("eval_timeout_s") is not None:
            t_max = max(t_max or 0.0, float(item["eval_timeout_s"]))
        if i == 0 and item.get("benchmark") is not None:
            bench = item["benchmark"]
    unbound = sorted(set(doc["expected"]) - buffers.keys())
    if unbound:
        return None, None, _bad(
            f"[expected] names {unbound}, which no step binds: a buffer no "
            "launch touches has no end state to judge", "program_unbound")
    names = list(buffers)
    outputs = [b["output"] for b in buffers.values()]
    for b in buffers.values():
        if b["read_only"]:
            b["output"]["role"] = "input"
    cubins = [slot["cubin"] for slot in slots.values()]
    if len(outputs) > 16:
        return None, None, _bad(f"the program uses {len(outputs)} buffers; one "
                                "KernelBox launch holds 16", "program_too_many_buffers")
    merged = {"cubins": [base64.b64encode(c).decode() for c, _f in cubins],
              "func_names": [f for _c, f in cubins],
              "plan": {"steps": plan_steps}, "outputs": outputs, "n": n_max}
    if t_max is not None:
        merged["eval_timeout_s"] = min(60.0, t_max * len(plan_steps))
    if bench is not None:
        merged["benchmark"] = bench
    layout = {"buffers": names, "cubins": cubins,
              "slots": [{k: slot[k] for k in ("target", "function", "patch_id")}
                        for slot in slots.values()],
              "steps": [{"kernel": s["kernel"], "cubin": plan_steps[k]["kernel"]}
                        for k, s in enumerate(doc["steps"])]}
    return merged, layout, None


def _baseline_cubins(cfg, pid: str, doc: dict, layout: dict):
    from ..versions import ref_pin, resolve_snapshot
    from . import VERDICT_BRIEF, version_cubin_payload
    from .patches import frozen_version_gate
    from .project2_store import artifact_name
    by_tid = {}
    for st in doc["steps"]:
        tid = st["tid"]
        if tid in by_tid:
            continue
        # the pin exactly as the target's heads store it, resolved for that target
        an = artifact_name(pid, tid)
        vid = doc["versions"].get(tid) or None          # an empty entry falls back to the pin, as it always did
        if vid is None:
            vid, _rc, function = ref_pin(cfg.data_dir, an)
            # a baseline runs each step's own function, so a pin of another one (ref_set's `function`) would run the
            # pinned version's namesake instead; a pin of the one function the
            # target's steps launch is that same baseline
            if function and any(slot["target"] == tid and function not in (sym, slot["function"])
                                for (_c, sym), slot in zip(layout["cubins"], layout["slots"])):
                return None, None, refuse(409, "resolve", "ref_function_program",
                                          f"target {tid!r}: its reference pin names function {function!r}, and a "
                                          "program's baseline runs each step's own function, so it cannot use "
                                          "that pin",
                                          hint="pin the target's version without a function, or name the baseline "
                                               "in the program's [versions]")
        if vid is None:
            by_tid[tid] = None
            continue
        desc, snap = resolve_snapshot(cfg.data_dir, vid, kernel=an)
        if desc is None or snap is None:
            return None, None, refuse(409, "resolve", "compare_ref",
                                      f"target {tid!r}: reference version {vid!r} "
                                      "is unknown or failed its integrity check")
        gate = frozen_version_gate(cfg, desc, action="run")
        if gate is not None:
            return None, None, gate
        code, cp = version_cubin_payload(cfg.data_dir, desc, workdir=cfg.workdir)
        if code != 200:
            return None, None, (code, cp)
        verdict = cp["verdict"]
        by_tid[tid] = (vid, cp["cubin"], {k: verdict[k] for k in VERDICT_BRIEF if k in verdict})
    if not any(by_tid.values()):
        return None, None, refuse(400, "request", "compare_needs_ref",
                                  "compare needs a baseline: pin a reference on "
                                  "a step's target (ref_set {name, version}) or "
                                  "name one in the program's [versions]")
    blobs, sides = [], []
    for k, (raw, _fn) in enumerate(layout["cubins"]):
        st = next(s for j, s in enumerate(doc["steps"])
                  if layout["steps"][j]["cubin"] == k)
        got = by_tid.get(st["tid"])
        blobs.append(got[1] if got else raw)
        side = {"target": st["tid"], "version": got[0] if got else "current"}
        if got:
            side["schedule_verdict"] = got[2]
        else:
            from .cubin_ref import schedule_of
            slot = layout["slots"][k]
            side.update(schedule_of(cfg, artifact_name(pid, slot["target"]), slot["patch_id"], raw))
        sides.append(side)
    return blobs, sides, None


def _refs_into(cfg, items_blobs, *, share: bool):
    from . import cubin_ref
    from .compileiq_ops import _boundary_name
    flat = [b for _it, blobs in items_blobs for b in blobs]
    with _mcp.using(getattr(cfg, "boundary", None)):
        where = _boundary_name(cfg)
        recs, bad = cubin_ref.export_refs(flat, boundary=where, share=share)
    if bad is not None:
        return None, bad
    bad = cubin_ref.check_one_item(recs)
    if bad is not None:
        return None, bad
    k = 0
    for it, blobs in items_blobs:
        it["cubins"] = [recs[k + j]["ref"] for j in range(len(blobs))]
        k += len(blobs)
    return [cubin_ref.public(r) for r in recs], None


_READBACK_KEYS = frozenset({"readback", "readback_elements", "readback_storage"})
STEP_ALONE_CAVEAT = (
    "it starts from each buffer's declared fill, not from what earlier "
    "steps write, so a step that reads an earlier step's output sees that "
    "fill (often zeros)")
PROGRAM_READBACK_HINT = (
    "to judge the chain up to a step, save a shorter program that ends "
    "there and pin [expected] sha256 values; to read one step's output on "
    "made-up inputs, run that step alone: project_run {id, plan: {project, "
    "program, step}, readback: ...} (" + STEP_ALONE_CAVEAT + ")")
CHAIN_TIMING_NOTE = (
    "the whole chain per launch: KernelBox times the chain as one launch "
    "and gives no per-step time. One step's time on the chain's real inputs: "
    "the difference of two programs that end one step apart. project_run "
    "{id, plan: {project, program, step}, bench: true} times one step alone, "
    "but " + STEP_ALONE_CAVEAT)


def _bench_view(b) -> Optional[dict]:
    if not isinstance(b, dict):
        return None
    return {k: b[k] for k in ("median_us", "mean_us", "min_us", "mean_ci95_us",
                              "launches_per_sample", "verify") if k in b}


def op_program_run(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """``project_run {id, program, gpu_type?, bench?, compare?, timeout?,
    dry_run?: true | "submit"}`` (both: the items, not run)."""
    t0 = time.monotonic()
    from .project2_store import _load_project2
    allowed = {"id", "program", "gpu_type", "bench", "compare", "timeout",
               "dry_run"}
    bad = sorted(k for k in body if k not in allowed and not str(k).startswith("_"))
    rb = [k for k in bad if k in _READBACK_KEYS]
    if rb:
        return refuse(400, "request", "program_no_readback",
                      f"project_run {{program}} takes no {rb[0]!r}: a program "
                      "run returns each buffer's sha256 after the last step, "
                      "not its values, and no step's output on its own",
                      hint=PROGRAM_READBACK_HINT)
    if bad:
        return refuse(400, "request", "unknown_key",
                      f"project_run {{program}}: unknown key(s) {bad}; it takes "
                      f"{sorted(allowed)}")
    pid = body.get("id")
    proj, err = _load_project2(cfg, pid)
    if err is not None:
        return err
    name, err = _program_name(body)
    if err is not None:
        return err
    dry = body.get("dry_run")
    if dry is True:
        dry = "submit"     # a program's dry run is its items: the one thing it resolves to
    if dry not in (None, False, "submit"):
        return _bad("a program's dry_run is true or \"submit\" (the items, not run)")
    compare = body.get("compare", False)
    from .run.prepare import compare_flag_refusal
    why = compare_flag_refusal(compare)
    if why is not None:
        return _bad(why)
    d, derr = programs_dir(cfg, pid)
    if derr is not None:
        return 200, {"ok": False, "stage": "persist", "error": derr}
    if not os.path.isdir(d):
        return _no_program(cfg, pid, name)     # before eval_lock, which would make the directory
    path = os.path.join(d, f"{name}.toml")
    from .plan_files import eval_lock as _eval_lock
    # Hold the save lock through the last recheck, including A -> B -> A changes.
    with _eval_lock(d, f"program-{name}"):
        got = _load_checked(cfg, pid, proj, name, d, path)
        if got[0] is None:
            return got[1]
        text, doc = got
        gt = body.get("gpu_type") if body.get("gpu_type") is not None else (
            doc["gpu_type"] if doc["gpu_type"] is not None else proj.get("gpu_type"))
        if gt is None:
            # the saved default GPU, which the builds below target: a dispatch naming none goes
            # to the boundary's default, which may not load them
            gt = cfg.gpu_type
        # a plain run takes the program's bench unless its timed is false; bench: true times with the
        # program's own table, as a launch plan's does (run/resolve.py)
        req = body.get("bench")
        if req is True and isinstance(doc["bench"], dict):
            bench = doc["bench"]
        elif req is not None:
            bench = req
        else:
            bench = doc["bench"] if doc["bench_timed"] else None
        if _program_bench_refusal(bench):
            return _bad(PROGRAM_SPAN_WHY)
        timeout = body.get("timeout") if body.get("timeout") is not None else doc["timeout"]
        for tid in dict.fromkeys(s["tid"] for s in doc["steps"]):
            bad = _ensure_built(cfg, pid, proj, tid, gt, dry == "submit")
            if bad is not None:
                return bad
        # only a dry run's items go to an agent; a run sends them as this serve's own client
        built = _assemble(cfg, pid, name, doc, gt, bench, timeout, compare,
                          share=dry == "submit")
        if built[0] is None:
            return built[1]
        items, layout, sides, refs = built
        bad = _still_the_program(cfg, pid, proj, name, d, path, text)
        if bad is not None:
            return bad
    steps_view = [{"kernel": s["kernel"], "kernel_index": layout["steps"][k]["cubin"]}
                  for k, s in enumerate(doc["steps"])]
    # a run's refs name this serve's own staged blobs, which an agent's key cannot read: only the
    # dry run's, its shared copies, go in a reply
    head = {"project": pid, "program": name, "gpu_type": gt,
            "buffers": layout["buffers"], "steps": steps_view,
            **_schedule_head(cfg, pid, layout, sides),
            **({"cubin_refs": refs} if dry == "submit" else {}),
            **({"baseline": sides} if sides else {})}
    if dry == "submit":
        import json
        submit = {"items": items, **({"gpu_type": gt} if gt else {})}
        return 200, {"ok": True, "stage": "done", **head, "submit": submit,
                     "item_bytes": len(json.dumps(submit, separators=(",", ":"))),
                     "how": "pass submit to KernelBox submit_cubin_batch "
                            "unchanged; outputs[i] is buffers[i], judged by "
                            "its sha256 after the last step",
                     "elapsed_ms": _ms(t0)}
    from .. import mcp_exec
    from ..kbox_client import KboxMcpError

    want = _identity(items)

    def _rebuild():
        # Restage/re-export only if bytes, launches, buffers, seeds and references retain exact identity.
        with _eval_lock(d, f"program-{name}"):
            why = _still_the_program(cfg, pid, proj, name, d, path, text)
            again = (None, why) if why is not None else _assemble(
                cfg, pid, name, doc, gt, bench, timeout, compare, share=False)
        why = again[1] if again[0] is None else None
        if why is None:
            n_items, _n_layout, n_sides, _n_refs = again
            if _identity(n_items) != want or n_sides != sides:
                why = refuse(409, "kernelbox-mcp", "program_changed",
                             "a staged blob was missing, and the re-export "
                             "names other bytes (a re-pin, a rebuild or a new "
                             "plan in between): run the program again")
            else:
                items[:] = n_items
                return None

        class _Bad:
            reason = (why[1] or {}).get("error")
            detail = why[1]
        return _Bad()
    try:
        with _mcp.using(getattr(cfg, "boundary", None)):
            results = mcp_exec._dispatch_with_restage(items, _rebuild, gt, None)
    except KboxMcpError as e:
        out = e.to_payload()
        out.update(head, ok=False, verdict="refused",
                   code=out.get("code") or f"kernelbox_{e.stage}")
        return 502, out
    # Recheck schedule inputs after dispatch; preserve the exported baseline verdict.
    head.update(_schedule_head(cfg, pid, layout, sides))
    return 200, _verdict(head, doc, layout, items, results, compare, t0)


def _schedule_head(cfg, pid, layout, sides) -> dict:
    """Read dispatch-byte schedule verdicts per kernel; any unverified candidate or baseline prevents pass."""
    from .cubin_ref import schedule_of, schedule_verified
    from .project2_store import artifact_name as _an
    kernels = []
    for k, (raw, fn) in enumerate(layout["cubins"]):
        slot = layout["slots"][k]
        kernels.append({"kernel_index": k, "target": slot["target"],
                        "function": fn, "patch_id": slot["patch_id"],
                        **schedule_of(cfg, _an(pid, slot["target"]),
                                      slot["patch_id"], raw)})
    unverified = [f"{x['target']}::{x['function']}" for x in kernels
                  if not schedule_verified(x)]
    unverified += [f"baseline {x['target']}@{x['version']}" for x in (sides or [])
                   if not schedule_verified(x)]
    out = {"kernels": kernels,
           "schedule": "unverified" if unverified else "verified"}
    if unverified:
        out["schedule_unverified"] = unverified
    return out


def _assemble(cfg, pid, name, doc, gt, bench, timeout, compare, *, share: bool):
    exports = []
    for i, st in enumerate(doc["steps"]):
        p, bad = _export_step(cfg, pid, name, i, st, gpu_type=gt, bench=bench,
                              timeout=timeout, share=share)
        if bad is not None:
            return None, bad
        exports.append(p)
    item, layout, bad = merge(doc, exports)
    if bad is not None:
        return None, bad
    cur_blobs = [c for c, _f in layout["cubins"]]
    pairs = [(item, cur_blobs)]
    sides = None
    items = [item]
    if compare:
        base_blobs, sides, bad = _baseline_cubins(cfg, pid, doc, layout)
        if bad is not None:
            return None, bad
        # as run's Compare: judged on Compare's own measured length over its rounds, before
        # _refs_into stages anything (design section 9)
        from ..mcp_bench import (PHASED_COMPARE_HINT, PHASED_COMPARE_TOO_LONG, compare_rounds,
                                 phased_compare_too_long)
        from .timing_verdict import COMPARE_ROUNDS, compare_phased
        timed = compare_phased(item.get("benchmark"))
        why = phased_compare_too_long(timed, compare_rounds(timed, COMPARE_ROUNDS))
        if why is not None:
            return None, refuse(409, "request", PHASED_COMPARE_TOO_LONG, why,
                                hint=PHASED_COMPARE_HINT)
        import copy
        a = copy.deepcopy(item)
        for o in a["outputs"]:
            # Baseline builds lack candidate signature evidence: classify their buffers as outputs.
            o.pop("role", None)
        judged = list(range(len(item["outputs"])))
        a["repeat"] = {"runs": 2, "outputs": judged}
        item["repeat"] = {"runs": 1, "outputs": judged, "reference": {"item": 0}}
        items = [a, item]
        pairs = [(a, base_blobs), (item, cur_blobs)]
        # the baseline and the current build may not share a context their state outlives;
        # the round copies below inherit the item key, and _verdict checks the results
        from .run.input_checks import keep_apart, mark_apart
        steps = [st for st in (item.get("plan") or {}).get("steps") or [] if isinstance(st, dict)]
        layout["session_marks"] = keep_apart([
            (blobs[st["kernel"]] if isinstance(st.get("kernel"), int) and st["kernel"] < len(blobs)
             else None, layout["cubins"][st["kernel"]][1] if isinstance(st.get("kernel"), int)
             and st["kernel"] < len(layout["cubins"]) else None, {"shmem": st.get("smem") or 0}, None)
            for blobs in (base_blobs, cur_blobs) for st in steps])
        mark_apart(layout["session_marks"], items, [])
    refs, bad = _refs_into(cfg, pairs, share=share)
    if bad is not None:
        return None, bad
    if compare:
        items, layout["abba"] = _abba_rounds(items)
    return items, layout, sides, refs


def _abba_rounds(items: list):
    """A timed compare's ``[baseline, current]`` -> ``(items, abba)``: the two checked items
    with round 0's share of the benchtime, then timing-only round copies for rounds 1..3 in
    ABBA order (mcp_bench.abba_plan), or round 1 alone for a phased bench on a KernelBox that caps
    each phase (mcp_bench.compare_rounds). Each round loads both builds' modules anew in its own
    order, because a copy shares a module only when both sides run the same cubins
    (mcp_bench.round_copy). The copies carry no ``repeat``, so the current build's on-GPU
    reference stays item 0. A phased bench measures Compare's own length where the phases are
    the server's (timing_verdict.compare_phased). ``abba`` is None untimed, else ``{"rounds",
    "sides"}`` (each copy's side, 0 the baseline), ``note`` when the measured length changed,
    and ``left_out`` when the compare runs one round: a split under the worker's minimum, or
    copies past the dispatch's limits."""
    from ..mcp_bench import abba_one_round_why, abba_plan, compare_rounds, round_copy
    from .pair_ops import _limit_why
    from .timing_verdict import COMPARE_ROUNDS, compare_phased
    bench = items[-1].get("benchmark")
    if len(items) != 2 or not isinstance(bench, dict):
        return items, None
    said = []
    bench = compare_phased(bench, said)
    if said:
        items = [dict(it, benchmark=dict(bench)) for it in items]
    note = {"note": said[0]} if said else {}
    rounds = compare_rounds(bench, COMPARE_ROUNDS)
    first, copies = abba_plan(bench, rounds)
    if not copies:
        return items, {"rounds": 1, "sides": [],
                       "left_out": abba_one_round_why(bench, rounds), **note}
    round0 = [dict(it, benchmark=dict(first)) for it in items]
    out = round0 + [round_copy(round0[s], dict(round0[s]["benchmark"], **b),
                               other=round0[1 - s]) for s, b in copies]
    why = _limit_why(out)
    if why is not None:
        # multi-cubin items are large: past the dispatch's limits the two checked items time
        # the whole benchmark in one round, as a compare's and a pair's copies do
        return items, {"rounds": 1, "sides": [], "left_out": why, **note}
    return out, {"rounds": rounds, "sides": [s for s, _b in copies], **note}


def _load_checked(cfg, pid, proj, name, d, path):
    text, bad = read_confined(d, path)
    if bad is not None:
        return None, bad
    if text is None:
        return None, _no_program(cfg, pid, name)
    doc, why = parse_program(text, proj)
    if why is not None:
        return None, (400, {"ok": False, "stage": "parse", "code": "bad_program",
                            "error": why})
    bad = check_steps(cfg, pid, name, text, doc)
    if bad is not None:
        return None, bad
    return text, doc


def _still_the_program(cfg, pid, proj, name, d, path, text):
    got = _load_checked(cfg, pid, proj, name, d, path)
    if got[0] is None:
        return got[1]
    if got[0] != text:
        return refuse(409, "plan", "program_stale",
                      f"program {name!r} was saved again during this run: run "
                      "it again")
    return None


def _identity(items: list) -> list:
    import json
    out = []
    for it in items:
        c = dict(it)
        c["cubins"] = [x.get("sha256") if isinstance(x, dict) else
                       hashlib.sha256(base64.b64decode(x)).hexdigest()
                       for x in it.get("cubins") or []]
        out.append(json.dumps(c, sort_keys=True, default=str))
    return out


_ELEM = {"float32": "f32", "float64": "f64", "float16": "f16", "bfloat16": "bf16",
         "int32": "i32", "uint32": "u32", "int64": "i64", "uint64": "u64",
         "int16": "i16", "uint16": "u16", "int8": "i8", "uint8": "u8"}


def _seed_expect(seed) -> dict:
    if not isinstance(seed, dict):
        return {"source": "none"}
    if seed.get("fill") == "zeros":
        return {"source": "zeros"}
    if "file" in seed:
        return {"source": "file", "sha256": seed.get("sha256")}
    if "data_b64" in seed:
        return {"source": "inline"}
    if "pattern" in seed:
        try:
            sent = _dg.recipe_digest(seed)
        except ValueError:
            sent = None
        if sent:
            exp = {"source": "pattern", "digest": sent}
            if _dg.sha256_hex(sent):
                exp["sha256"] = _dg.sha256_hex(sent)
            return exp
        import json
        key = hashlib.sha256(json.dumps(seed, sort_keys=True,
                                        default=str).encode()).hexdigest()
        return {"source": "pattern", "sha256": None, "worker_built": True,
                "recipe_key": key}
    return {"source": "?"}


def _echo_meta(item: dict, names: list) -> list:
    meta = []
    for nm, o in zip(names, item.get("outputs") or []):
        dt, _, n = str(o.get("spec") or "").partition(";n=")
        meta.append({"name": nm, "count": int(n) if n.isdigit() else -1,
                     "elem": _ELEM.get(dt.strip(), dt.strip()),
                     "seed_source": _seed_expect(o.get("seed"))["source"]})
    return meta


def _judge_result(res, item: dict, names: list, what: str) -> Optional[str]:
    from ..mcp_result import check_seed_echo
    from kerneltools.run_echoes import RemoteRunError, check_echoes
    if not isinstance(res, dict):
        return f"{what}: no result"
    if not isinstance(res.get("outputs"), list) or not res["outputs"]:
        err = res.get("error")
        return f"{what}: " + str(err.get("message") if isinstance(err, dict)
                                 else err or "it ran nothing")
    bad = check_seed_echo(res, [_seed_expect(o.get("seed"))
                                for o in item.get("outputs") or []])
    if bad:
        return f"{what}: {bad}"
    try:
        check_echoes(res, item, _echo_meta(item, names))
    except RemoteRunError as e:
        return f"{what}: {e}"
    return None


def _verdict(head: dict, doc: dict, layout: dict, items: list, results,
             compare: bool, t0):
    res = list(results or [])
    names = layout["buffers"]

    whats = ["the baseline (item 0)", "the current build (item 1)"] if compare \
        else ["the program"]
    # Report unexpected writes to inputs even on refused/failed replies.
    from ..mcp_result import role_input_written
    from .run import role_warning_text
    rw = role_warning_text([
        (f"{names[oi]} ({w_what})" if compare else names[oi], w)
        for r, w_what in zip(res, whats)
        for oi, w in role_input_written(r) if oi < len(names)])
    said = {"role_warning": rw} if rw else {}

    def error(why):
        return {"ok": False, "stage": "run", **head, "verdict": "error",
                "error": why, **said, "elapsed_ms": _ms(t0)}
    if not items:
        return error("the program dispatched no items")
    if len(res) != len(items):
        return error(f"KernelBox answered {len(res)} result(s) for "
                     f"{len(items)} item(s)")
    # the checked items lead; a timed compare's round copies follow (layout["abba"])
    n_checked = len(whats)
    cur, base = res[n_checked - 1], (res[0] if compare else None)
    def refused(what, err):
        return {"ok": False, "stage": "run", **head, "verdict": "refused",
                "code": err["code"],
                "error": f"{what}: {err.get('message') or err['code']}",
                **said, "elapsed_ms": _ms(t0)}
    marks = layout.get("session_marks") or {}
    if marks:
        # the round copies time the compare, so they ran apart too
        from ..mcp_result import session_echo_refusal
        for k in range(n_checked, len(res)):
            echo = session_echo_refusal(res[k], dict(marks)) if isinstance(res[k], dict) else None
            if echo is not None:
                return refused(f"round copy {k}", {"code": echo[1], "message": echo[0]})
    for r, it, what in zip(res[:n_checked], items, whats):
        err = r.get("error") if isinstance(r, dict) else None
        if isinstance(r, dict) and r.get("ok") is not True \
                and isinstance(err, dict) and err.get("code"):
            return refused(what, err)   # before the outputs judge
        if marks and isinstance(r, dict):
            from ..mcp_result import session_echo_refusal
            echo = session_echo_refusal(r, dict(marks))
            if echo is not None:
                return refused(what, {"code": echo[1], "message": echo[0]})
        why = _judge_result(r, it, names, what)
        if why:
            return error(why)
    # One seeded recipe must produce identical bytes across the batch.
    from ..mcp_result import _worker_seed_disagreement
    ctxs = [(None, None, {"seed_expects": [
        dict(_seed_expect(o.get("seed")), param=oi)
        for oi, o in enumerate(it.get("outputs") or [])]}) for it in items]
    dis = _worker_seed_disagreement(res[:n_checked], ctxs[:n_checked])
    if dis:
        return error(next(iter(dis.values())))
    # a round copy whose seed echoes do not show the checked items' inputs (a missing or
    # contradicting echo, or a worker-built recipe that came out as other bytes), or whose
    # benchmark echoes do not confirm what it was sent, loses its round, not the compare
    from ..mcp_result import check_seed_echo
    from kerneltools.run_echoes import bench_key_echo_refusal
    copy_seed_why = {}
    for i in range(n_checked, len(res)):
        r = res[i] if isinstance(res[i], dict) else {}
        if r.get("ok") is not True:
            continue
        bad = check_seed_echo(r, [_seed_expect(o.get("seed"))
                                  for o in items[i].get("outputs") or []])
        if not bad:
            got = _worker_seed_disagreement(res[:n_checked] + [r],
                                            ctxs[:n_checked] + [ctxs[i]])
            bad = (got.get(n_checked) or next(iter(got.values()))) if got else None
        if bad:
            copy_seed_why[i] = f"its seeds: {bad}"
            continue
        # and a copy whose benchmark does not confirm a key only its echo shows
        bad = bench_key_echo_refusal(items[i].get("benchmark"), r.get("benchmark"))
        if bad:
            copy_seed_why[i] = f"its benchmark: {bad}"
    # A failed candidate reference comparison is fail; every other ok:false is error.
    for r, what in zip(res, whats):
        if r.get("ok") is True:
            continue
        if compare and r is cur and cur["repeat"].get("wrong") is True:
            continue
        b = r.get("benchmark") if isinstance(r.get("benchmark"), dict) else {}
        err = r.get("error")
        if isinstance(err, dict) and err.get("code"):
            return refused(what, err)
        return error(f"{what}: KernelBox says ok: false ("
                     + str((err.get("message") if isinstance(err, dict) else err)
                           or b.get("withheld") or b.get("verify")
                           or "no reason given") + ")")
    bufs, fails = [], []
    for i, bname in enumerate(names):
        o = cur["outputs"][i]
        row = {"name": bname, "sha256": o["sha256"], "digest": o["sha256"][:16],
               "nbytes": o.get("nbytes")}
        if bname in doc["expected"]:
            row["expected"] = doc["expected"][bname]
            row["match"] = o["sha256"] == doc["expected"][bname]
            if not row["match"]:
                fails.append(bname)
        if base is not None:
            words = (cur["repeat"].get("first_run_wrong_words") or {}).get(str(i))
            row["ref_sha256"] = base["outputs"][i]["sha256"]
            row["wrong_words"] = words
            row["same_as_ref"] = (words == 0
                                  and row["ref_sha256"] == o["sha256"])
            if not row["same_as_ref"]:
                fails.append(bname)
        bufs.append(row)
    if compare:
        if cur["repeat"].get("wrong") is not False:
            fails.append("(the reference compare does not say wrong: false)")
        if base["repeat"].get("stable") is not True:
            # A nondeterministic baseline proves no candidate agreement.
            fails.append("(the baseline is not deterministic: repeat.stable "
                         "is not true)")
    judged = bool(doc["expected"]) or compare
    verdict = ("fail" if fails else "pass") if judged else ("ran" if not fails
                                                            else "error")
    if verdict == "pass" and head.get("schedule") != "verified":
        # Unverified dispatch schedules never publish bare pass.
        verdict = "unverified"
    out = {"ok": not fails, "stage": "done", **head, "verdict": verdict,
           "buffers": bufs, **({"failed": sorted(set(fails))} if fails else {}),
           "note": (("the end-state bytes matched, but the schedule of "
                     + ", ".join(head.get("schedule_unverified") or [])
                     + " is not verified (kernels[].schedule_verdict, "
                       "unverified_schedule)") if verdict == "unverified" else
                    "judged on the end state only: each buffer's sha256 after "
                    "the last step" if judged else
                    "ran: nothing to judge (no [expected], no compare); the "
                    "digests are the end state"),
           "gpu": {k: (cur.get("gpu") or {}).get(k)
                   for k in ("device_name", "gpu_type_requested", "uuid")}}
    out.update(said)
    if compare:
        out["repeat"] = {k: cur["repeat"].get(k) for k in (
            "wrong", "wrong_words", "wrong_runs", "first_wrong_run")}
        out["ref_stable"] = base["repeat"].get("stable")
    b1 = cur.get("benchmark")
    if isinstance(b1, dict):
        out["timing"] = {"chain": _bench_view(b1), "note": CHAIN_TIMING_NOTE}
        if b1.get("withheld"):
            out["timing"]["withheld"] = b1["withheld"]
        if base is not None and isinstance(base.get("benchmark"), dict):
            from ..mcp_result import batch_gpus
            from .timing_verdict import GPU_UNPROVEN, same_dispatch, split_gpus_why
            b0 = base["benchmark"]
            out["timing"]["ref_chain"] = _bench_view(b0)
            # the two items, one whole chain each, must have run on one chip
            gpus = batch_gpus(res, [isinstance(r, dict) and r.get("ok") is True for r in res])
            rounds, br = _program_rounds(layout.get("abba"), res, n_checked, copy_seed_why)
            if br is not None:
                out["bench_rounds"] = br
                if gpus["same_gpu"] is not True:
                    # no time of a split dispatch stands, and an unproven board is said
                    br["same_gpu"] = gpus["same_gpu"]
                    if gpus["same_gpu"] is False:
                        why = split_gpus_why(gpus["uuids"])
                        for row in br["items"]:
                            if "benchmark" in row:
                                row["benchmark"] = {"withheld": why}
            if b0.get("withheld") or b1.get("withheld"):
                out["timing"]["compare"] = {
                    "call": "INCONCLUSIVE", "why": "a side's timings were "
                    "withheld (its check launch disagreed)"}
            elif gpus["same_gpu"] is False:
                # no time of a split dispatch stands, so neither chain shows one
                why = split_gpus_why(gpus["uuids"])
                out["timing"].update(chain={"withheld": why}, ref_chain={"withheld": why},
                                     withheld=why)
                out["timing"]["compare"] = {"call": "INCONCLUSIVE", "same_gpu": False, "why": why}
            else:
                out["timing"]["compare"] = same_dispatch(b0, b1, cur.get("gpu"), rounds=rounds)
                failed = [row for row in (br or {}).get("items") or () if not row["ok"]]
                if failed:
                    # as a run compare's: a round copy that failed, was withheld or seeded other
                    # bytes may mean work skipped or changed on later launches, so no call
                    why = ("; ".join(f"round {row['round']}'s {row['side']} item failed: "
                                     f"{str(row.get('why'))[:160]}" for row in failed)
                           + ", so no timing call")
                    out["timing"]["compare"].update(
                        call="INCONCLUSIVE", why=why,
                        withheld_rounds=sorted({row["round"] for row in failed}))
                    out["timing"]["withheld"] = why
                elif gpus["same_gpu"] is None:
                    out["timing"]["compare"].update(call="INCONCLUSIVE", same_gpu=None,
                                                    why=GPU_UNPROVEN)
                if out["timing"]["compare"].get("call") != "PARITY":
                    # D8: the tail charge explains only the PARITY it made, as in timing_block
                    out["timing"]["compare"].pop("tail_charge_us", None)
                if out["timing"]["compare"].get("call") not in ("FASTER", "SLOWER", "PARITY"):
                    # the own-launches note explains only the call it made
                    out["timing"]["compare"].pop("own_launches", None)
                if rounds is not None and not failed:
                    # each chain over every round, as the call is: round 0 alone is a quarter
                    # of the samples, and the one round the others correct
                    from .timing_verdict import pool_side
                    for key, side in (("ref_chain", 0), ("chain", 1)):
                        pooled = pool_side([pair[side] for pair in rounds])
                        if pooled is not None:
                            out["timing"][key] = dict(_bench_view(pooled),
                                                      pooled_rounds=pooled["pooled_rounds"])
    out["elapsed_ms"] = _ms(t0)
    return out


def _program_rounds(abba, res: list, n_checked: int, seed_why: dict):
    """A timed compare's rounds -> ``(rounds, bench_rounds)``: ``[(baseline block, current
    block), ...]`` for timing_verdict.same_dispatch (None for one round, as a compare from
    before the rounds was judged), and the reply's ``bench_rounds`` (None untimed). A copy
    that failed, was withheld, seeded other bytes or did not confirm its benchmark echoes
    (``seed_why``) leaves its round's pair incomplete."""
    if not isinstance(abba, dict):
        return None, None
    names = ("baseline", "current")
    br = {"rounds": abba["rounds"],
          "order": "".join("AB" if k % 2 == 0 else "BA" for k in range(abba["rounds"]))}
    if abba.get("left_out"):
        br["left_out"] = abba["left_out"]
    if abba.get("note"):
        br["note"] = abba["note"]
    sides = [0, 1] + list(abba["sides"])
    pairs = [[None, None] for _ in range(abba["rounds"])]
    rows = []
    for i, side in enumerate(sides):
        r = res[i] if i < len(res) and isinstance(res[i], dict) else {}
        b = r.get("benchmark") if isinstance(r.get("benchmark"), dict) else None
        why = seed_why.get(i)
        if why is None and i >= n_checked and (r.get("ok") is not True or b is None
                                               or b.get("withheld")):
            err = r.get("error")
            why = str((err.get("message") if isinstance(err, dict) else err)
                      or ("its timings were withheld: %s" % b["withheld"]
                          if (b or {}).get("withheld") else
                          "it returned no benchmark" if r.get("ok") is True and b is None
                          else "the item failed"))[:300]
        # the checked items' own verdict judges them; their blocks time round 0 as before
        row = {"item": i, "side": names[side], "round": 0 if i < 2 else 1 + (i - 2) // 2,
               "ok": (r.get("ok") is True or i < n_checked) and why is None}
        if b is not None:
            row["benchmark"] = _bench_view(b) if not b.get("withheld") else \
                {"withheld": b["withheld"]}
        if why is not None:
            row["why"] = why
        rows.append(row)
        if row["ok"] and b is not None and not b.get("withheld") and row["round"] < len(pairs):
            pairs[row["round"]][side] = b
    br["items"] = rows
    if abba["rounds"] < 2:
        return None, br
    return [tuple(p) for p in pairs], br
