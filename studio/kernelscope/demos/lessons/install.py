#!/usr/bin/env python3
"""Install the CUDA Explorer lessons into a serve, check them, and record their captures.

    python3 install.py --list                                   # the lessons, in order
    python3 install.py --readme                                 # README.md's lesson table, regenerated
    python3 install.py --mcp "$KERNELSCOPE_MCP_URL"             # install every lesson (one project)
    python3 install.py --base http://127.0.0.1:8321             # ... into a serve's HTTP API
    python3 install.py --mcp "$KERNELSCOPE_MCP_URL" --only 05-01_first_blocks --check
    python3 install.py --mcp "$KERNELSCOPE_MCP_URL" --only 05-01 05-02 --record
    python3 install.py --mcp "$KERNELSCOPE_MCP_URL" --only 05-01 --project my_staging --check
    python3 install.py --root ../case_studies --list            # the older scratch-kernel set

The lessons are ONE KernelScope project (``lessons.json``: schema
``kscope-lessons@2``, its project id, name and picker category, the shared
files under ``common/``, and the parts in order). A part is a numbered
directory (``05_inline_sass``) and a lesson a numbered directory in it
(``05_inline_sass/01_first_blocks``) holding ``<slug>.cu`` (``first_blocks.cu``:
a header that lists the sections, shared code, then one section per step of
the story, each with its kernels and the explanation of what the tools show
about them, and Try it last), one launch plan per kernel function
(``<function>.toml``; a named plan is ``<function>@<plan>.toml``),
``lesson.json`` and, once recorded, ``captures/``. The lesson's id, and its
project target's id, is ``<part number>-<lesson number>_<slug>``
(``05-01_first_blocks``); ``--only`` takes that id, its ``05-01`` prefix or
the slug.

    {"schema": "kscope-lesson@2", "title": ..., "gpu_type": "RTX-PRO-6000", "arch": "sm_120a",
     "kernelscope": [...], "hardware": [...],       what it teaches
     "steps": [{"id", "what", "tool", "args",       one tool call each, in order
                "expect": [{"at", "equals"|"in"|"min"|"max"}],     optional: a check
                "capture": {"text": "/ptr"} | {"keep": ["/ptr", ...]} | {}}]}   optional

Installing saves the project document (``project_save``: the shared files and
every lesson's .cu, one target each; ``project_meta`` files it under its
picker heading), then per lesson: ``project_build`` of its target for its
arch, ``inline_sass`` when its file holds a ``__sass__`` block (the patch,
verified before the reply), and every plan, both as the target artifact's
plan (``plan {name}``, what ``run``/``ktime``/``trace`` read) and as the
project's (``plan {project, target}``, what ``project_run`` reads). When
every ``__sass__`` block has an ``else`` body, ``project_build`` also builds
and pins the ``__ref`` twin, which launches with its kernel's plans. A lesson
that checks a SASS kernel puts the CUDA kernel it must match beside it in the
same file. ``--project ID`` installs
into another project id (a staging copy). ``--only`` lays its lessons over
the project's saved copy, so installers working on different lessons at
once keep each other's files; without it the project holds every lesson.

A step is one tool call: an MCP tool name (over HTTP the op of the same
name, ``run`` -> ``sassrun``, ``propose_version`` -> ``recompile``). Its
``name`` defaults to the lesson's target artifact (for a tool that takes
one, but not a program plan, ``plan {project, program}``) and a GPU verb
gets the lesson's ``gpu_type``; a top-level ``"key": null`` leaves the key
out, its default too. The string arguments
``"$project"``, ``"$target"`` and ``"$artifact"`` are the project id, the
lesson's target id and its artifact name. ``"refusal": true`` marks a step
whose point is a refusal: it passes when the tool refuses, and ``expect``
reads the refusal. An argument ``{"$from": "<step id>", "at": "/ptr"}`` is
the value at that JSON pointer of an earlier step's reply (a ktime's
``run_id`` for ``ktime_report``). ``expect`` judges the reply (``at`` is a
JSON pointer; ``--check`` and ``--record`` both judge). ``capture`` saves the
reply under ``captures/`` (``--record``): ``text`` keeps the one string at
that pointer as a ``.txt`` (the tools' own text forms: ``ktime_report``,
``sass_trace_get {format: "table"}``, ``trace_get``'s matrix, ...),
``keep`` keeps those pointers of the JSON reply, and ``{}`` keeps it whole.
Every capture is scrubbed first: timings, storage notes, the execution and
provenance blocks go; URLs, host paths and GPU board ids are redacted (live
URLs and hosts stay out of the repo). ``captures/index.json`` lists every
file with its call, the GPU and the day it was recorded.

GPU time costs money: ``--record``/``--check`` run the lessons in an order
that keeps one GPU type busy at a time (all of one ``gpu_type``, then the
next), so a warm container serves them back to back.

A ``kscope-lessons@1`` set (``case_studies/``) is the older layout: one
scratch kernel per lesson directory ``<name>/<name>.cu``, built under its
own name, with ``<name>__ref`` twins.

The MCP token is read from the environment (``--token-env``, default
KERNELSCOPE_MCP_TOKEN), never from the command line. A serve that answers
"not yet" (``busy``: another op holds the lane or the serve's parallel-op
cap is reached; ``verification``: a new patch's proof has not returned), or
whose connection drops, is asked again. Exit status 1 names every lesson that failed. Standard library only.
"""
from __future__ import annotations

import argparse
import datetime
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "kscope-lesson@1"
CAPTURES_SCHEMA = "kscope-lesson-captures@1"
#: tools that dispatch to a GPU: a step of one gets the lesson's gpu_type
GPU_TOOLS = {"run", "ktime", "sass_trace", "trace", "sweep", "profile", "ref_compare", "project_run", "project_trace",
             "bench_pair"}
#: tools that take no artifact `name` (a step of one gets none by default):
#: extra-tests/kernelscope/test_lessons.py holds this to the MCP catalog
NO_NAME_TOOLS = frozenset({
    "compare", "comparison_get", "compileiq_cancel", "compileiq_list",
    "compileiq_result", "compileiq_servers", "compileiq_status", "compileiq_validate", "correlate",
    "get_page", "get_version", "gpu_queue_cancel", "h5_accuracy", "h5_case_compare", "h5_diff", "h5_list", "h5_meta",
    "h5_slice", "h5_stats", "import_binary", "import_launch", "isa_skim", "kernel_text_search", "list_kernels",
    "numscope_diff", "project_build", "project_build_upgrade", "project_delete", "project_entries",
    "project_load", "project_meta", "project_run", "project_save", "project_trace", "put_artifact",
    "rebuild", "retention", "run_result", "sass_atlas", "sass_capture", "sass_check", "sass_diff", "sass_sb_queues",
    "settings", "status", "store_export", "store_import",
    "trace_diff", "tutorial_offer", "workspace_free", "workspace_rules", "workspace_usage", "workspaces"})
#: the arch a GPU type builds for: a step that rebuilds the target for another
#: GPU (project_build {gpu_type}) changes the arch its later captures name
GPU_ARCH = {"L4": "sm_89", "L40S": "sm_89", "A10G": "sm_86", "A100-40GB": "sm_80",
            "RTX-PRO-6000": "sm_120a", "H100": "sm_90a", "H100!": "sm_90a", "H200": "sm_90a",
            "B200": "sm_100a", "B300": "sm_103a"}
#: an MCP tool whose serve op has another name
HTTP_OP = {"run": "sassrun", "propose_version": "recompile"}
#: the course builds with nvcc's own defaults (IEEE math, no --use_fast_math).
#: KernelScope's builds default to fast math and an empty flag list keeps that
#: default, so the opt-out has to be named: in every build the installer asks
#: for, and as the project document's seed for each target's build record, so a
#: rebuild from the web UI makes the same SASS the captures show
NVCC_FLAGS = ["--no-fast-math"]
#: a GPU reply that came back pending is polled this long at most
POLL_S = 1200
#: a busy serve is asked again this many times, BUSY_WAIT_S apart
BUSY_TRIES, BUSY_WAIT_S = 30, 10
#: README.md's generated lesson table sits between these lines
TABLE_BEGIN, TABLE_END = "<!-- lessons:begin -->\n", "<!-- lessons:end -->"
#: reply keys that say where a run happened: never in a capture, not even
#: by an explicit `keep` pointer (one that names them refuses)
_WHERE = frozenset({"execution", "endpoint", "run_provenance"})
#: reply keys a whole-reply capture drops: when and how it ran, not what it
#: shows (a `keep` pointer may still choose one, e.g. a lesson about paging)
_DROP = _WHERE | frozenset({"timings", "storage_warning", "server_ms", "worker_timings",
                            "bench_rounds", "omitted", "page", "deadline", "undo",
                            "batch_glue_s", "placement_s", "seed_memo_s", "worker_s"})
#: request keys only the MCP tools take: a serve's HTTP ops refuse them
MCP_ONLY_KEYS = frozenset({"detail", "max_bytes"})
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]+")
_UUID = re.compile(r"\b(?:GPU-)?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HOST_PATH = re.compile(r"/(?:state|home|root|tmp|mnt|opt|Users|private|var)/[^\s\"']*")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_HOSTNAME = re.compile(r"\b(?:[A-Za-z0-9-]+\.)+(?:com|net|org|io|run|dev|app|ai|cloud|internal)\b")
_TOKEN = re.compile(r"\b(?:sk-kbox-|kgs-|ghp_|github_pat_|hf_)[A-Za-z0-9_-]{8,}")
#: a Modal call or container id (fc-, ta- and so on, then a 26-letter ULID)
_MODAL_ID = re.compile(r"\b(?:fc|ta|ap|fu|im|in|sb)-[0-9A-Z]{26}\b")
#: the short board id the tools print after a device name ("[NVIDIA L4 aaaa0001]"),
#: or after a GPU type and its board name ("L4 [aaaa0001]", "B300 SXM6 AC [bbbb0002]")
_BOARD_TAG = re.compile(r"\b(NVIDIA [^\[\]\"\n]{1,60}?) ([0-9a-f]{8})\b")
#: the short board id after the word board ("measured on board aaaa0001")
_BOARD_WORD = re.compile(r"\bboard [0-9a-f]{8}\b")
_TYPE_TAG = re.compile(r"\b((?:L40S|L4|A10G|A100[\w-]*|H100!?|H200|B200|B300|RTX-PRO-6000|RTX PRO 6000|GB[23]00)"
                       r"(?: [A-Z0-9][A-Za-z0-9-]*){0,5}) \[[0-9a-f]{8}\]")
#: a capture bigger than this is a mistake: choose `keep` pointers or a text form
CAPTURE_MAX_BYTES = 96 * 1024


class Refused(Exception):
    pass


# ---------------------------------------------------------------------------
# the lessons
# ---------------------------------------------------------------------------

SCHEMA_V2 = "kscope-lesson@2"
_PART_DIR = re.compile(r"^(\d\d)_[a-z0-9_]+$")
_LESSON_DIR = re.compile(r"^(\d\d)_([a-z0-9_]+)$")


def index(root: Path = HERE) -> dict:
    """``lessons.json``: the set's schema, project and parts."""
    return json.loads((Path(root) / "lessons.json").read_text(encoding="utf-8"))


def is_project(root: Path = HERE) -> bool:
    return index(root).get("schema") == "kscope-lessons@2"


def lesson_order(root: Path = HERE) -> list:
    """Every lesson id, in order: a project set's ``<part>-<n>_<slug>`` ids
    (parts in lessons.json order, lessons by directory number), or an older
    set's names (lessons.json's lists)."""
    doc = index(root)
    if doc.get("schema") != "kscope-lessons@2":
        return [n for part in doc["parts"] for n in part["lessons"]]
    out = []
    for part in doc["parts"]:
        pm = _PART_DIR.match(part["dir"])
        for d in sorted((Path(root) / part["dir"]).iterdir()):
            m = _LESSON_DIR.match(d.name)
            if pm and m and (d / "lesson.json").is_file():
                out.append(f"{pm.group(1)}-{m.group(1)}_{m.group(2)}")
    return out


def lesson_dir(lid: str, root: Path = HERE) -> Path:
    """A lesson id's directory: ``05-01_first_blocks`` -> ``05_inline_sass/01_first_blocks``."""
    if not is_project(root):
        return Path(root) / lid
    pnum, rest = lid.split("-", 1)
    for part in index(root)["parts"]:
        if part["dir"].startswith(pnum + "_"):
            return Path(root) / part["dir"] / rest
    raise Refused(f"no part numbered {pnum} for lesson {lid!r}")


def part_title(lid: str, root: Path = HERE) -> str:
    """A project lesson's part title (lessons.json), the heading its target is listed under."""
    pnum = lid.split("-", 1)[0]
    for part in index(root)["parts"]:
        if part["dir"].startswith(pnum + "_"):
            return part["title"]
    raise Refused(f"no part numbered {pnum} for lesson {lid!r}")


def resolve_ids(names, root: Path = HERE) -> list:
    """``--only`` words -> lesson ids: an id, its ``05-01`` prefix or its slug."""
    order = lesson_order(root)
    out = []
    for w in names:
        hits = [i for i in order if i == w or i.split("_", 1)[0] == w
                or (is_project(root) and i.split("_", 1)[1] == w)]
        if len(hits) != 1:
            # a lesson being written: a directory with a lesson.json
            if not is_project(root) and (Path(root) / w / "lesson.json").is_file():
                hits = [w]
            else:
                raise Refused(f"{w!r} names {len(hits)} lessons (see --list)")
        out.append(hits[0])
    return out


def load_lesson(name: str, root: Path = HERE) -> dict:
    d = lesson_dir(name, root)
    meta = json.loads((d / "lesson.json").read_text(encoding="utf-8"))
    want = SCHEMA_V2 if is_project(root) else SCHEMA
    if meta.get("schema") != want:
        raise Refused(f"{name}/lesson.json: schema is {meta.get('schema')!r}, not {want!r}")
    if is_project(root):
        slug = name.split("_", 1)[1]
        main = d.relative_to(Path(root)).as_posix() + f"/{slug}.cu"
        extra = {"target": name, "slug": slug, "main": main}
    else:
        main = f"{name}.cu"
        extra = {"target": None, "slug": name, "main": main}
    source = (Path(root) / main if is_project(root) else d / main).read_text(encoding="utf-8")
    plans = []
    for p in sorted(d.glob("*.toml")):
        fn, _, plan_name = p.stem.partition("@")
        plans.append({"function": fn, "plan_name": plan_name or None,
                      "source": p.read_text(encoding="utf-8")})
    # "checks" is the first spelling of "steps" (steps with no capture)
    steps = meta.get("steps", meta.get("checks")) or []
    return dict(meta, name=name, dir=d, source=source, plans=plans, steps=steps, **extra)


def _cell(items: list) -> str:
    """A table cell of short phrases; ``__trace_diff__`` must not render bold."""
    return ", ".join(items).replace("__", "\\_\\_")


def markdown_table(root: Path = HERE) -> str:
    """The README's lesson table (between its lessons:begin/end markers),
    from lessons.json and every lesson.json: ``--table`` prints it."""
    doc = index(root)
    out, i = [], 0
    if doc.get("schema") == "kscope-lessons@2":
        order = lesson_order(root)
        for part in doc["parts"]:
            pnum = part["dir"][:2]
            out += [f"### {pnum}. {part['title']}", "",
                    "| Lesson | GPU | CUDA Explorer | Also shows |", "|---|---|---|---|"]
            for n in (x for x in order if x.startswith(pnum + "-")):
                m = load_lesson(n, root)
                out.append(f"| [`{n.split('_', 1)[0]}`]({m['main']}) {m['title']} "
                           f"| {m['gpu_type']} ({m['arch']}) "
                           f"| {_cell(m['kernelscope'])} | {_cell(m.get('hardware') or [])} |")
            out.append("")
        return "\n".join(out).rstrip() + "\n"
    for part in doc["parts"]:
        out += [f"### {part['title']}", "",
                "| # | Lesson | GPU | CUDA Explorer | Also shows |", "|---|---|---|---|---|"]
        for n in part["lessons"]:
            i += 1
            m = load_lesson(n, root)
            out.append(f"| {i} | [`{n}`]({n}/{n}.cu): {m['title']} | {m['gpu_type']} ({m['arch']}) "
                       f"| {_cell(m['kernelscope'])} | {_cell(m.get('hardware') or [])} |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def twin_ops(source: str) -> list:
    """The ops after the build that make the lesson's patch: the same rule
    as the tutorials' (lineinfo_split.tutorial.twin_ops). The reference a
    source states is built when a compare asks for it, never by the install."""
    return ["inline_sass"] if "__sass__(" in source else []


# ---------------------------------------------------------------------------
# two ways to reach a serve
# ---------------------------------------------------------------------------

#: refusals that mean "not yet": another op holds the lane or the serve's
#: parallel-op cap is reached (busy), a new patch's background verification
#: has not returned (verification), a build is still in its second phase
RETRY_CODES = frozenset({"busy", "verification", "upgrade_pending"})


def _busy(reply) -> bool:
    return isinstance(reply, dict) and reply.get("ok") is False and reply.get("code") in RETRY_CODES


class HttpServe:
    """A serve's own HTTP API (``POST /api/<op>``)."""

    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def _once(self, tool: str, args: dict) -> dict:
        op = HTTP_OP.get(tool, tool)
        args = {k: v for k, v in args.items() if k not in MCP_ONLY_KEYS}
        req = urllib.request.Request(f"{self.base}/api/{op}", data=json.dumps(args).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=POLL_S) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            try:
                return json.loads(e.read().decode("utf-8", "replace"))
            except ValueError:
                return {"ok": False, "error": f"HTTP {e.code} from /api/{op}"}

    def call(self, tool: str, args: dict) -> dict:
        for _ in range(BUSY_TRIES):
            try:
                reply = self._once(tool, args)
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError,
                    TimeoutError) as e:
                # a dropped connection is asked again; the serve keeps a GPU
                # op running when its client goes, so a rerun may queue behind it
                reply = {"ok": False, "code": "busy", "error": f"transport: {e!r}"}
            if not _busy(reply):
                return reply
            time.sleep(BUSY_WAIT_S)
        return reply


class McpServe(HttpServe):
    """A serve's /mcp over streamable HTTP: initialize, then tools/call."""

    def __init__(self, url: str, token: str):
        self.url, self.token, self.session, self.n = url, token, None, 0
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "kscope-lessons"}})
        self._rpc("notifications/initialized", notify=True)

    def _rpc(self, method, params=None, notify=False):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self.n += 1
            msg["id"] = self.n
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(self.url, data=json.dumps(msg).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                self.session = r.headers.get("Mcp-Session-Id") or self.session
                body, ctype = r.read().decode("utf-8", "replace"), r.headers.get("Content-Type") or ""
        except urllib.error.HTTPError as e:
            body, ctype = e.read().decode("utf-8", "replace"), e.headers.get("Content-Type") or ""
        if notify:
            return None
        if "text/event-stream" in ctype:
            body = "\n".join(l[5:].strip() for l in body.splitlines() if l.startswith("data:"))
        return json.loads(body)

    def _once(self, tool: str, args: dict) -> dict:
        msg = self._rpc("tools/call", {"name": tool, "arguments": args})
        if "result" not in msg:
            return {"ok": False, "error": f"JSON-RPC error {msg.get('error')}"}
        res = msg["result"]
        sc = res.get("structuredContent")
        if sc is None:
            try:
                sc = json.loads(res["content"][0]["text"])
            except (KeyError, IndexError, ValueError, TypeError):
                sc = {"ok": False, "error": str(res.get("content"))[:500]}
        return sc


def finished(serve, reply: dict, detail: str = None) -> dict:
    """A GPU verb past its wait answers ``{pending, id}``: poll it to the end
    and fetch its result at the step's ``detail``; one still pending after
    POLL_S is a refusal, never a reply."""
    if not (isinstance(reply, dict) and reply.get("pending") and reply.get("id")):
        return reply
    rid, t0 = reply["id"], time.time()
    while True:
        st = serve.call("run_status", {"id": rid})
        if st.get("state") in ("done", "failed", "error", "cancelled") or st.get("done"):
            break
        if time.time() - t0 >= POLL_S:
            return {"ok": False, "code": "pending_timeout",
                    "error": f"run {rid} still pending after {POLL_S} s"}
        time.sleep(5)
    got = serve.call("run_result", {"id": rid, "detail": detail or "standard", "max_bytes": 4194304})
    if isinstance(got, dict) and got.get("pending"):
        return {"ok": False, "code": "pending_timeout", "error": f"run {rid} finished but its result is pending"}
    return got


# ---------------------------------------------------------------------------
# install, steps, captures
# ---------------------------------------------------------------------------

def _need(reply: dict, what: str) -> dict:
    if not (isinstance(reply, dict) and reply.get("ok")):
        words = str((reply or {}).get("error") or reply)
        hint = reply.get("hint") if isinstance(reply, dict) else None
        if what == "inline_sass" and hint:
            # a scheduling refusal names its cause in the error's first line and its fix in `hint`, both
            # kept whole: cut, they can stop before the CALL that causes it or the one pair you can fix
            words = f"{words.partition(chr(10))[0]} The fix: {hint}"
        else:
            words = words[:400]
        raise Refused(f"{what}: {(reply or {}).get('code')}: {words}")
    if what.startswith("plan") and reply.get("broken"):
        raise Refused(f"{what}: the plan does not evaluate: {reply.get('eval')}")
    return reply


def install(serve, lesson: dict) -> None:
    name, arch = lesson["name"], lesson["arch"]
    if lesson.get("build"):
        _need(serve.call("launch_spec", {"name": name, "build": lesson["build"]}), "launch_spec")
    built = _need(serve.call("propose_version", {"name": name, "source": lesson["source"],
                                                 "arch": arch, "need_ptx": False}), "build")
    for op in twin_ops(lesson["source"]):
        # the patch is verified before the reply: a deferred check can be cut
        # off with the lane worker and leave an unverified patch on top. It is
        # for the state the build left, its reply's `working`
        _need(serve.call(op, {"name": name, "verify": "inline", "expect": built.get("working")}), op)
    # the reference, once a compare builds it, launches with these plans too (serve/plan_names.py:plan_owner)
    for p in lesson["plans"]:
        body = {"name": name, "function": p["function"], "source": p["source"]}
        if p["plan_name"]:
            body["plan_name"] = p["plan_name"]
        _need(serve.call("plan", body), f"plan {name}:{p['function']}")


def project_doc(root: Path, lessons: list, pid: str) -> dict:
    """The project@2 document: the shared files, and every lesson's .cu as
    one target each."""
    doc = index(root)
    files = {c: {"content": (Path(root) / c).read_text(encoding="utf-8")}
             for c in doc.get("common") or []}
    targets = []
    for les in lessons:
        files[les["main"]] = {"content": les["source"]}
        targets.append({"id": les["target"], "main": les["main"], "group": part_title(les["name"], root)})
    own = doc["project"]
    return {"schema": "lineinfo-split/project@2",
            "name": own["name"] if pid == own["id"] else pid,
            "files": files, "targets": targets, "nvcc_flags": list(NVCC_FLAGS)}


def merged_doc(saved: dict, mine: dict) -> dict:
    """``saved`` (the serve's copy) with ``mine``'s files and targets laid
    over it: what an ``--only`` install into the full project saves, so
    two installers working on different lessons keep each other's files."""
    have = {t.get("id"): t for t in saved.get("targets") or []}
    have.update({t["id"]: t for t in mine["targets"]})
    keep = {k: v for k, v in saved.items() if k not in _SERVE_KEYS}     # dims, defaults, notes, ...
    return dict(keep, schema=mine["schema"], name=mine["name"],
                files=dict(saved.get("files") or {}, **mine["files"]),
                targets=sorted(have.values(), key=lambda t: t.get("id") or ""))


#: keys of a loaded project that the serve stamps, not the document's own
_SERVE_KEYS = frozenset({"id", "updated_ns", "created_ns", "file_sha256", "ok"})


def _missing_project(reply) -> bool:
    """project_load's answer for an id that has no document yet."""
    return (isinstance(reply, dict) and reply.get("ok") is False
            and str(reply.get("error") or "").startswith("no project"))


def save_project(serve, root: Path, lessons: list, pid: str, merge: bool = False) -> None:
    mine = project_doc(root, lessons, pid)
    for _ in range(BUSY_TRIES):
        body = {"id": pid, "project": mine}
        if merge:
            # whole, not paged: a long reply comes back as page handles
            load = {"id": pid, "max_bytes": 4194304} if isinstance(serve, McpServe) else {"id": pid}
            got = serve.call("project_load", load)
            if _missing_project(got):
                # none yet: save as new (0), so a second installer that also
                # saw none gets a conflict and merges, instead of overwriting
                body = {"id": pid, "project": mine, "expect_updated_ns": 0}
            else:
                saved = _need(got, f"project_load {pid}").get("project") or {}
                if not all(isinstance(f, dict) and isinstance(f.get("content"), str)
                           for f in (saved.get("files") or {}).values()):
                    raise Refused(f"project_load {pid}: the saved copy came back without its files' text")
                body = {"id": pid, "project": merged_doc(saved, mine),
                        "expect_updated_ns": int(saved.get("updated_ns") or got.get("updated_ns") or 0)}
        rep = serve.call("project_save", body)
        if not (merge and isinstance(rep, dict) and rep.get("stage") == "conflict"):
            break
        time.sleep(1)      # another installer saved in between: merge again
    _need(rep, "project_save")
    category = index(root)["project"].get("category")
    if category:
        _need(serve.call("project_meta", {"id": pid, "category": category}), "project_meta")


def install_target(serve, lesson: dict, pid: str) -> str:
    """Build one lesson's target, patch its blocks, save its plans; its
    artifact name."""
    rep = _need(serve.call("project_build", {"id": pid, "target": lesson["target"],
                                             "gpu_type": lesson["gpu_type"],
                                             "nvcc_flags": list(NVCC_FLAGS)}),
                f"project_build {lesson['target']}")
    name = rep["name"]
    if "__sass__(" in lesson["source"]:
        # the patch is verified before the reply: a deferred check can be cut
        # off with the lane worker and leave an unverified patch on top. A
        # lesson whose blocks need one scheduling mode for the whole file names
        # it in lesson.json's "patch" ({"mode": "exact"})
        _need(serve.call("inline_sass", dict({"name": name, "verify": "inline", "expect": rep.get("working")},
                                             **(lesson.get("patch") or {}))), "inline_sass")
    for p in lesson["plans"]:
        extra = {"plan_name": p["plan_name"]} if p["plan_name"] else {}
        _need(serve.call("plan", dict({"name": name, "function": p["function"],
                                       "source": p["source"]}, **extra)),
              f"plan {p['function']}")
        _need(serve.call("plan", dict({"project": pid, "target": lesson["target"],
                                       "function": p["function"], "source": p["source"]}, **extra)),
              f"project plan {p['function']}")
    return name


def artifact_names(serve, pid: str) -> dict:
    """{target id: artifact name} of an installed project."""
    rep = _need(serve.call("project_entries", {"id": pid}), "project_entries")
    return {tid: row.get("artifact_name") for tid, row in (rep.get("targets") or {}).items()}


def pointer(doc, at: str):
    """The value at JSON pointer ``at`` (RFC 6901: "" or "/a/0/b"), or KeyError."""
    if not isinstance(at, str) or (at and not at.startswith("/")):
        raise KeyError(f"not a JSON pointer: {at!r}")
    cur = doc
    for raw in at.split("/")[1:]:
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", key) or int(key) >= len(cur):
                raise KeyError(at)
            cur = cur[int(key)]
        elif isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            raise KeyError(at)
    return cur


def judge(reply: dict, expect: dict) -> str:
    """'' when the reply holds the expectation, else why not."""
    try:
        got = pointer(reply, expect["at"])
    except (KeyError, IndexError, ValueError):
        return f"{expect['at']} is missing"
    if "equals" in expect and got != expect["equals"]:
        return f"{expect['at']} = {got!r}, wanted {expect['equals']!r}"
    if "in" in expect and got not in expect["in"]:
        return f"{expect['at']} = {got!r}, wanted one of {expect['in']!r}"
    if "min" in expect and not (isinstance(got, (int, float)) and got >= expect["min"]):
        return f"{expect['at']} = {got!r}, wanted >= {expect['min']}"
    if "max" in expect and not (isinstance(got, (int, float)) and got <= expect["max"]):
        return f"{expect['at']} = {got!r}, wanted <= {expect['max']}"
    return ""


def resolve(args, replies: dict):
    """``args`` with every ``{"$from": step, "at": ptr}`` replaced by that
    earlier step's value."""
    if isinstance(args, dict):
        if set(args) == {"$from", "at"}:
            if args["$from"] not in replies:
                raise Refused(f"$from names step {args['$from']!r}, which has not run")
            return pointer(replies[args["$from"]], args["at"])
        return {k: resolve(v, replies) for k, v in args.items()}
    if isinstance(args, list):
        return [resolve(v, replies) for v in args]
    return args


def _board_ids(doc, out: set) -> set:
    """Every GPU board id in a reply (``uuid``/``gpu_uuid`` values, and their
    8-hex prefixes, which the tools print beside the device name)."""
    if isinstance(doc, dict):
        for k, v in doc.items():
            if k in ("uuid", "gpu_uuid") and isinstance(v, str):
                bare = v.removeprefix("GPU-")
                out.update({bare, bare[:8]})
            else:
                _board_ids(v, out)
    elif isinstance(doc, list):
        for v in doc:
            _board_ids(v, out)
    return out


def scrub_text(text: str, boards: set) -> str:
    text = _TOKEN.sub("<token>", _URL.sub("<url>", _UUID.sub("<board>", text)))
    text = _HOST_PATH.sub("<path>", _BOARD_TAG.sub(r"\1 <board>", text))
    text = _HOSTNAME.sub("<host>", _IPV4.sub("<ip>", text))
    text = _TYPE_TAG.sub(r"\1 [<board>]", text)
    text = _BOARD_WORD.sub("board <board>", text)
    text = _MODAL_ID.sub("<redacted>", text)
    for b in sorted(boards, key=len, reverse=True):
        if len(b) >= 8:
            text = text.replace(b, "<board>")
    return text


def scrub(doc, boards: set):
    """A reply as a capture keeps it: no timings, notes or execution block;
    no URL, host path or GPU board id."""
    if isinstance(doc, dict):
        return {(scrub_text(k, boards) if isinstance(k, str) else k): scrub(v, boards)
                for k, v in doc.items() if k not in _DROP}
    if isinstance(doc, list):
        return [scrub(v, boards) for v in doc]
    if isinstance(doc, str):
        return scrub_text(doc, boards)
    return doc


def _scrub_kept(v, boards: set):
    """A `keep` pointer's value: its own keys stay, what lies below them is
    scrubbed as a reply is."""
    if isinstance(v, dict):
        return {(scrub_text(k, boards) if isinstance(k, str) else k): scrub(x, boards)
                for k, x in v.items() if k not in _WHERE}
    return scrub(v, boards)


def _device(doc):
    """The GPU's name, as the reply gives it (``device`` or ``device_name``)."""
    if isinstance(doc, dict):
        for k in ("device", "device_name"):
            if isinstance(doc.get(k), str):
                return doc[k]
        for v in doc.values():
            got = _device(v)
            if got:
                return got
    elif isinstance(doc, list):
        for v in doc:
            got = _device(v)
            if got:
                return got
    return None


def capture_file(step: dict, n: int, reply: dict, lesson: dict, day: str) -> tuple:
    """(file name, bytes, index row) of one step's capture."""
    spec = step["capture"]
    boards, device = _board_ids(reply, set()), _device(reply)
    args = step["resolved_args"]
    call = {"tool": step["tool"], "args": args}
    gpu = args.get("gpu_type") if step["tool"] in GPU_TOOLS else None
    row = {"step": step["id"], "what": step["what"], "call": scrub(call, boards),
           "gpu_type": gpu, "device": scrub_text(device, boards) if gpu and device else None,
           "recorded": day}
    if "text" in spec:
        body = pointer(reply, spec["text"])
        if not isinstance(body, str):
            raise Refused(f"step {step['id']}: {spec['text']} is a {type(body).__name__}, not text")
        name = f"{n:02d}_{step['id']}.txt"
        head = [f"# {step['what']}", f"# {step['tool']} {json.dumps(row['call']['args'], sort_keys=True)}"]
        if row["gpu_type"]:
            head.append(f"# recorded on {row['device'] or row['gpu_type']}, {day}")
        elif "name" in args:
            head.append(f"# recorded {day} (the kernel {args['name']})")
        else:
            head.append(f"# recorded {day} ({step.get('build_arch') or lesson['arch']} build)")
        data = ("\n".join(head) + "\n\n" + scrub_text(body, boards).rstrip() + "\n").encode()
    else:
        where = [p for p in spec.get("keep") or [] if set(p.split("/")) & _WHERE]
        if where:
            raise Refused(f"step {step['id']}: keep {where} names where the run happened")
        if spec.get("keep"):
            # a chosen pointer is kept as chosen (scrubbed below it); a whole
            # reply loses _DROP's keys
            kept = {p: _scrub_kept(pointer(reply, p), boards) for p in spec["keep"]}
        else:
            kept = scrub(reply, boards)
        name = f"{n:02d}_{step['id']}.json"
        data = (json.dumps(dict(row, reply=kept), indent=1, sort_keys=True,
                           ensure_ascii=True) + "\n").encode()
    if len(data) > CAPTURE_MAX_BYTES:
        raise Refused(f"step {step['id']}: its capture is {len(data)} bytes (cap {CAPTURE_MAX_BYTES}): "
                      "keep fewer pointers, or capture a text form")
    return name, data, dict(row, file=name)


def edited(source: str, edits: list) -> str:
    """The lesson's source with ``[{"old", "new"}, ...]`` applied in order;
    each ``old`` must occur exactly once in the text it edits."""
    for e in edits:
        n = source.count(e["old"])
        if n != 1:
            raise Refused(f"an edit's old text occurs {n} times, not once: {e['old'][:60]!r}")
        source = source.replace(e["old"], e["new"])
    return source


def _placeholders(args, ctx: dict):
    """``"$project"``, ``"$target"`` and ``"$artifact"`` string arguments,
    filled in; a ``"$main"`` key is the lesson file's project path, and
    ``{"$source": [{"old", "new"}, ...]}`` its text with those edits applied
    (``[]``: as written), so a step posts a version of the lesson's own file
    without holding a copy of it."""
    if isinstance(args, dict):
        if set(args) == {"$source"} and "$source_text" in ctx:
            return edited(ctx["$source_text"], args["$source"])
        return {(ctx.get("$main", k) if k == "$main" else k): _placeholders(v, ctx)
                for k, v in args.items()}
    if isinstance(args, list):
        return [_placeholders(v, ctx) for v in args]
    if isinstance(args, str) and args in ctx and args != "$source_text":
        return ctx[args]
    return args


def _on_gpu(step: dict) -> bool:
    """Whether a step dispatches to a GPU: a GPU verb, except a ktime that
    only plans or checks (``plan_only: true``, ``check: true`` written as
    literals; one read with $from may resolve to false, so it counts as GPU)."""
    args = step.get("args") or {}
    return step["tool"] in GPU_TOOLS and not (
        step["tool"] == "ktime" and (args.get("plan_only") is True or args.get("check") is True))


def _from_ids(args) -> set:
    """The step ids an argument tree reads with {"$from": id}."""
    if isinstance(args, dict):
        out = {args["$from"]} if isinstance(args.get("$from"), str) else set()
        for v in args.values():
            out |= _from_ids(v)
        return out
    if isinstance(args, list):
        return set().union(*(_from_ids(v) for v in args)) if args else set()
    return set()


def _builds_target(step: dict, ctx: dict) -> bool:
    """Whether a step rebuilds the lesson's own target: a build of another
    target, or one the lesson expects to refuse, leaves its build as it was."""
    target = (step.get("args") or {}).get("target")
    return (step["tool"] == "project_build" and not step.get("refusal")
            and target in (None, "$target", ctx.get("$target")))


def _recorded_index(lesson: dict) -> tuple:
    """(index, {file: row number}) of the lesson's recorded captures/index.json,
    which a partial re-record replaces rows in. Raises when the file is
    missing or unreadable, belongs to another schema or lesson, or lists a
    file twice (which row would a new capture replace?) or a file that is no capture in captures/ (a re-record
    removes the files of rows it drops)."""
    index = json.loads((lesson["dir"] / "captures" / "index.json").read_text(encoding="utf-8"))
    at = {row["file"]: k for k, row in enumerate(index["files"])}
    if (index.get("schema"), index.get("lesson")) != (CAPTURES_SCHEMA, lesson["name"]):
        raise ValueError(f"it is {index.get('schema')} of {index.get('lesson')}, "
                         f"not {CAPTURES_SCHEMA} of {lesson['name']}")
    if len(at) != len(index["files"]):
        raise ValueError("it lists a file twice")
    if bad := [f for f in at if not isinstance(f, str) or f == "index.json" or os.path.basename(f) != f]:
        raise ValueError(f"it lists {bad[0]!r}, which is no capture file in captures/")
    return index, at


def _capture_names(lesson: dict) -> list:
    """``[((step id, its nth capturing use), file name)]`` of the lesson's capturing steps in step order. A capture's
    number is its place among the capturing steps, so a partial re-record writes the names a whole one does."""
    seen, out = {}, []
    for s in lesson["steps"]:
        if "capture" in s:
            nth = seen[s.get("id")] = seen.get(s.get("id"), -1) + 1
            out.append(((s.get("id"), nth), f"{len(out) + 1:02d}_{s['id']}.{'txt' if 'text' in s['capture'] else 'json'}"))
    return out


def _recorded_rows(index: dict) -> dict:
    """``{(step id, its nth row): row}`` of a recorded captures/index.json, which a partial re-record matches to
    the lesson's capturing steps, so a step taken out since the recording only renumbers the captures after it."""
    seen, out = {}, {}
    for row in index["files"]:
        nth = seen[row["step"]] = seen.get(row["step"], -1) + 1
        out[(row["step"], nth)] = row
    return out


def _unrecorded(lesson: dict, rows: dict = None) -> list:
    """The file names of the lesson's capturing steps that its recorded captures/ holds no capture of, by index row
    or by file (a partial re-record cannot make the ones it does not run). ``rows``: :func:`_recorded_rows` of the
    index, read here when not given. Raises as :func:`_recorded_index` does."""
    if rows is None:
        rows = _recorded_rows(_recorded_index(lesson)[0])
    out = lesson["dir"] / "captures"
    return [name for key, name in _capture_names(lesson)
            if key not in rows or not (out / rows[key]["file"]).is_file()]


def run_steps(serve, lesson: dict, mcp: bool, record: bool, ctx: dict = None,
              only_steps=None, no_gpu: bool = False) -> list:
    """Run every step of the lesson in order; write its captures when
    recording; the failures, as lines. ``ctx``: ``{"$project", "$target",
    "$artifact"}`` of a project lesson (its artifact is the default name).
    ``only_steps`` (step ids) or ``no_gpu`` (skip the GPU verbs) run a part
    of the lesson. ``no_gpu`` records nothing. ``only_steps`` with ``record``
    re-records only those steps' captures and keeps every other one, so a
    capture that needs no GPU can be redone without paying for the rest."""
    bad, replies, files, skipped = [], {}, [], set()
    build_arch = lesson["arch"]         # the arch the target is built for now
    if no_gpu:
        record = False
    # a capture's number is its place among the lesson's capturing steps, so a
    # partial re-record writes the same file names a whole one does
    slot = {i: k for k, i in enumerate((i for i, s in enumerate(lesson["steps"]) if "capture" in s), 1)}
    # a lesson --steps names no capture of is left alone, so only one it does name needs a recorded index
    if record and only_steps and any("capture" in s and s.get("id") in only_steps for s in lesson["steps"]):
        # a partial re-record keeps every other capture, so the index must hold one for each capturing step; say so
        # before any step runs, because the steps it would otherwise run first may be GPU dispatches
        try:
            gone = _unrecorded(lesson)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            why = f"{lesson['name']}: --steps re-records into a recorded captures/index.json: {e!r}"
            print(f"  [FAIL] {why}", flush=True)
            return [why]
        if gone:
            why = (f"{lesson['name']}: captures/ holds no {', '.join(gone)} to replace or keep "
                   "(the steps changed since it was recorded): record the whole lesson")
            print(f"  [FAIL] {why}", flush=True)
            return [why]
    unbuilt = None      # a build step --steps left out: what follows it would capture another build
    day = datetime.date.today().isoformat()
    ctx = ctx or {}
    own = ctx.get("$artifact") or lesson["name"]
    for i, step in enumerate(lesson["steps"]):
        if only_steps and step.get("id") not in only_steps:
            print(f"  [skip] {step.get('what') or step['tool']}", flush=True)
            if _builds_target(step, ctx):
                unbuilt = step.get("id", str(i))
            continue
        if _builds_target(step, ctx):
            unbuilt = None
        # under --no-gpu a step that reads a skipped GPU step's reply ($from)
        # is skipped with it (with --steps a missing dependency stays a failure)
        if no_gpu and (_on_gpu(step) or _from_ids(step.get("args")) & skipped):
            print(f"  [skip] {step.get('what') or step['tool']}", flush=True)
            skipped.add(step.get("id", str(i)))
            continue
        args = _placeholders(dict(step.get("args") or {}), ctx)
        # a program plan (plan {project, program}) names no artifact
        if step["tool"] not in NO_NAME_TOOLS and not (step["tool"] == "plan" and args.get("program") is not None):
            args.setdefault("name", own)
        if step["tool"] in GPU_TOOLS:
            args.setdefault("gpu_type", lesson["gpu_type"])
        if mcp:
            args.setdefault("max_bytes", 4194304)
        try:
            args = resolve(args, replies)
            args = {k: v for k, v in args.items() if v is not None}     # "key": null leaves it out
            # what a capture shows: the step's own {"$source": edits}, not
            # the whole file they make (it goes stale with every text change)
            written = resolve(_placeholders(dict(step.get("args") or {}),
                                            {k: v for k, v in ctx.items() if k != "$source_text"}),
                              replies)
        except (Refused, KeyError, IndexError, ValueError) as e:
            bad.append(f"{lesson['name']} step {step.get('id', i)}: {e}")
            print(f"  [FAIL] {step.get('what') or step['tool']}: {e}", flush=True)
            continue
        if step["tool"] == "inline_sass" and "expect" not in args and not args.get("dry_run"):
            # the working state the patch is for, the one the steps before left
            args["expect"] = (serve.call("state", {"name": args["name"], "max_bytes": 4194304}) or {}).get("working")
        reply = finished(serve, serve.call(step["tool"], args), args.get("detail"))
        if (step["tool"] == "project_build" and isinstance(reply, dict) and reply.get("ok") is not False
                and args.get("target") in (None, ctx.get("$target"))):
            # a successful build of this lesson's target: the arch it reports, or its GPU's
            got = reply.get("arch")
            if isinstance(got, str) and got.startswith("sm_"):
                build_arch = got
            elif args.get("gpu_type") in GPU_ARCH:
                build_arch = GPU_ARCH[args["gpu_type"]]
        replies[step.get("id", str(i))] = reply
        # a refusal is `ok: false` (or an error with no `ok`: a few readers
        # answer without one when they succeed)
        refused = (not isinstance(reply, dict) or reply.get("ok") is False
                   or ("ok" not in reply and "error" in reply))
        refused = refused and not step.get("refusal")
        why = ([f"refused: {(reply or {}).get('code')}: {str((reply or {}).get('error'))[:300]}"]
               if refused else [w for w in (judge(reply, e) for e in step.get("expect") or []) if w])
        if step.get("refusal") and not step.get("expect"):
            # an answer that is not the refusal would pass unseen
            why.append("a refusal step names its refusal in expect (e.g. /code)")
        print(f"  [{'ok' if not why else 'FAIL'}] {step.get('what') or step['tool']}"
              + ("" if not why else ": " + "; ".join(why)), flush=True)
        if why:
            bad.append(f"{lesson['name']} step {step.get('id', i)}: {'; '.join(why)}")
        elif record and "capture" in step and unbuilt:
            why = (f"{lesson['name']} step {step['id']}: --steps left out the build step {unbuilt} "
                   "before it, so it would capture another build: list that step too")
            bad.append(why)
            print(f"  [FAIL] {why}", flush=True)
        elif record and "capture" in step:
            # the call as written: the lesson's own name and the transport's
            # max_bytes go without saying; another kernel's name does not
            shown = {k: written.get(k, v) for k, v in args.items()
                     if k != "max_bytes" and not (k == "name" and v == own)
                     and (k != "expect" or k in written)}
            try:
                files.append(capture_file(dict(step, resolved_args=shown, build_arch=build_arch),
                                          slot[i], reply, lesson, day))
            except (Refused, KeyError, IndexError, ValueError) as e:
                bad.append(f"{lesson['name']} step {step['id']}: capture: {e!r}")
                print(f"  [FAIL] capture of {step['id']}: {e!r}", flush=True)
    # a partial re-record that captured nothing in this lesson (--steps names
    # another lesson's steps) leaves its captures/ alone
    if record and not bad and (files or not only_steps):
        out = lesson["dir"] / "captures"
        out.mkdir(exist_ok=True)
        if only_steps:
            # each new capture replaces its file and index row; the index's own
            # day stays the whole lesson's, and each row keeps its own day. A kept
            # capture takes its step's number now (a step taken out since the
            # recording moves the ones after it up), and a capture of a step that
            # no longer captures goes
            try:
                index, _ = _recorded_index(lesson)
                rows, names = _recorded_rows(index), _capture_names(lesson)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                why = f"{lesson['name']}: --steps re-records into a recorded captures/index.json: {e!r}"
                print(f"  [FAIL] {why}", flush=True)
                return [why]
            if gone := _unrecorded(lesson, rows):
                why = (f"{lesson['name']}: captures/ holds no {', '.join(gone)} to replace or keep "
                       "(the steps changed since it was recorded): record the whole lesson")
                print(f"  [FAIL] {why}", flush=True)
                return [why]
            fresh = {name: row for name, _, row in files}
            moves = [(rows[key]["file"], name) for key, name in names
                     if name not in fresh and rows[key]["file"] != name]
            # a kept capture is kept as its bytes, so it must be of the step's format (text or JSON) and tool now
            capturing = [s for s in lesson["steps"] if "capture" in s]
            if changed := [name for (key, name), s in zip(names, capturing) if name not in fresh and (
                    Path(rows[key]["file"]).suffix != Path(name).suffix
                    or (rows[key].get("call") or {}).get("tool") != s["tool"])]:
                why = (f"{lesson['name']}: {', '.join(changed)} was recorded in another format or with another "
                       "tool than its step has now: name those steps in --steps too, or record the whole lesson")
                print(f"  [FAIL] {why}", flush=True)
                return [why]
            index["files"] = [fresh.get(name) or dict(rows[key], file=name) for key, name in names]
            stale = ({row["file"] for row in rows.values()} - {name for _, name in names})
            # every file is written whole before any replaces its old one, so a
            # failed write leaves the captures and their index as they were
            body = (json.dumps(index, indent=1, sort_keys=True) + "\n").encode()
            try:
                moved = [(name, (out / old).read_bytes(), None) for old, name in moves]
            except OSError as e:
                why = f"{lesson['name']}: reading captures/: {e!r}"
                print(f"  [FAIL] {why}", flush=True)
                return [why]
            staged = [(out / f".{name}.new", out / name, data)
                      for name, data, _ in files + moved + [("index.json", body, None)]]
            try:
                for tmp, _, data in staged:
                    tmp.write_bytes(data)
            except OSError as e:
                for tmp, _, _ in staged:
                    tmp.unlink(missing_ok=True)
                why = f"{lesson['name']}: writing captures/: {e!r}"
                print(f"  [FAIL] {why}", flush=True)
                return [why]
            done = []
            try:
                for tmp, dest, _ in staged:
                    os.replace(tmp, dest)
                    done.append(dest.name)
            except OSError as e:
                # a rename in one directory almost never fails; when it does, say
                # which files moved, since captures/ no longer matches its index
                for tmp, _, _ in staged:
                    tmp.unlink(missing_ok=True)
                why = (f"{lesson['name']}: replacing captures/ stopped after {', '.join(done) or 'no file'}: "
                       f"{e!r}. Restore captures/ from git and run again")
                print(f"  [FAIL] {why}", flush=True)
                return [why]
            for old in sorted(stale):
                (out / old).unlink(missing_ok=True)
            # removed: the recorded captures no capturing step keeps
            print(f"  re-recorded {len(files)} capture(s) in {out.name}/"
                  + (f", renumbered {len(moves)}, removed {len(rows) - len(names)}" if stale else ""), flush=True)
            return bad
        else:
            for old in out.iterdir():
                old.unlink()
            for name, data, _ in files:
                (out / name).write_bytes(data)
            index = {"schema": CAPTURES_SCHEMA, "lesson": lesson["name"], "gpu_type": lesson["gpu_type"],
                     "arch": lesson["arch"], "recorded": day, "files": [row for _, _, row in files]}
        (out / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n",
                                        encoding="utf-8")
        print(f"  recorded {len(files)} capture(s) in {out.name}/", flush=True)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--base", help="a serve's HTTP base, e.g. http://127.0.0.1:8321")
    where.add_argument("--mcp", help="a serve's MCP endpoint URL (ends in /mcp)")
    ap.add_argument("--root", type=Path, default=HERE, help="the lesson set (a directory with lessons.json)")
    ap.add_argument("--token-env", default="KERNELSCOPE_MCP_TOKEN",
                    help="the environment variable that holds the MCP bearer token")
    ap.add_argument("--only", nargs="+", metavar="LESSON", help="these lessons only (id, NN-NN or slug)")
    ap.add_argument("--project", metavar="ID",
                    help="install into this project id instead (a staging copy)")
    ap.add_argument("--check", action="store_true", help="run each lesson's steps after installing it")
    ap.add_argument("--record", action="store_true", help="run the steps and write captures/")
    ap.add_argument("--no-install", action="store_true", help="run the steps on what is installed")
    ap.add_argument("--steps", help="only these step ids (comma-separated); with --record, re-records "
                                    "only their captures and keeps the others")
    ap.add_argument("--no-gpu", action="store_true",
                    help="with --check: skip the steps that run on a GPU (build-side checks only)")
    ap.add_argument("--list", action="store_true", help="list the lessons and exit")
    ap.add_argument("--table", action="store_true", help="print the README's lesson table and exit")
    ap.add_argument("--readme", action="store_true", help="write the table into README.md and exit")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    order = lesson_order(root)
    try:
        names = resolve_ids(a.only, root) if a.only else order
    except Refused as e:
        ap.error(str(e))
    if a.table:
        print(markdown_table(root), end="")
        return 0
    if a.readme:
        path = root / "README.md"
        head, rest = path.read_text(encoding="utf-8").split(TABLE_BEGIN, 1)
        path.write_text(head + TABLE_BEGIN + markdown_table(root) + TABLE_END
                        + rest.split(TABLE_END, 1)[1], encoding="utf-8")
        return 0
    if a.list:
        for n in names:
            meta = load_lesson(n, root)
            print(f"{n:28s} {meta['gpu_type']:13s} {meta['title']}")
        return 0
    if a.steps:
        known = {st.get("id") for n in names for st in load_lesson(n, root)["steps"]}
        unknown = sorted(set(a.steps.split(",")) - known)
        if unknown:
            ap.error(f"--steps names no step of these lessons: {', '.join(unknown)}")
    if not (a.base or a.mcp):
        ap.error("say where: --base URL or --mcp URL")
    serve = McpServe(a.mcp, os.environ.get(a.token_env, "")) if a.mcp else HttpServe(a.base)
    project = is_project(root)
    if a.project and not project:
        ap.error("--project needs a project lesson set (kscope-lessons@2)")
    # one GPU type at a time: a warm container serves the lessons back to back
    lessons = sorted((load_lesson(n, root) for n in names),
                     key=lambda m: (m["gpu_type"], order.index(m["name"]) if m["name"] in order else 0))
    failed, artifacts, pid = [], {}, None
    if project:
        own = index(root)["project"]["id"]
        pid = a.project or own
        try:
            if not a.no_install:
                # --only lays its lessons over the saved copy, so installers
                # working on different lessons at once keep each other's files
                merge = bool(a.only)
                in_doc = lessons if merge else [load_lesson(n, root) for n in order]
                save_project(serve, root, sorted(in_doc, key=lambda m: m["name"]), pid, merge)
                print(f"project {pid}: saved ({len(in_doc)} lesson(s){', merged' if merge else ''})",
                      flush=True)
            else:
                artifacts = artifact_names(serve, pid)
        except Refused as e:
            print(f"FAILED: {e}", file=sys.stderr)
            return 1
    for lesson in lessons:
        n = lesson["name"]
        print(f"{n} ({lesson['gpu_type']}, {lesson['arch']})", flush=True)
        try:
            ctx = None
            if project:
                if not a.no_install:
                    artifacts[n] = install_target(serve, lesson, pid)
                    print("  installed", flush=True)
                if not artifacts.get(n):
                    raise Refused(f"target {n} has no artifact in project {pid}: install it first")
                ctx = {"$project": pid, "$target": n, "$artifact": artifacts[n],
                       "$main": lesson["main"], "$source_text": lesson["source"]}
            elif not a.no_install:
                install(serve, lesson)
                print("  installed", flush=True)
            if a.check or a.record:
                if run_steps(serve, lesson, bool(a.mcp), a.record, ctx,
                             set(a.steps.split(",")) if a.steps else None, a.no_gpu):
                    failed.append(n)
        except Refused as e:
            print(f"  FAILED: {e}", flush=True)
            failed.append(n)
    if failed:
        print("failed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
