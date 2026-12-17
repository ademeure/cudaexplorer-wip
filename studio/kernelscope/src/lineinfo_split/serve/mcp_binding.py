"""The KernelScope MCP binding: ``POST /mcp`` (stateless JSON-RPC) over the op table, dispatched
like the ``/api/<op>`` routes, plus named adapters. A result over the call's ``max_bytes`` (64 KiB,
under Claude Code's 25 000-token cut) becomes an outline with a page handle (serve/mcp_pages.py).
"""
from __future__ import annotations

import contextlib
import json
import re
import threading
from rsi_core import forksafe
import time
from typing import Optional, Tuple

from rsi_core import exact_ints

from ..names import _MAX_NAME, _sanitize_name

from .mcp_pages import (  # noqa: F401
    _MAX_TEXT, _OPEN_MAX_KEYS, _PAGE_MAX_PER_ACTOR, _REFUSAL_CHARS, _STUB_KEYS, DEFAULT_MAX_BYTES,
    MIN_MAX_BYTES, _PageStore, cap_note_words, _bad, _cap_note, _dumps, _eval_verdict, _holder, _nbytes,
    _over_cap_result, _page_part, _pages, _resolve_pointer, is_plan_save, plan_save_outline,
    shape_reply)
from .principal import anonymous_bearer
from .run_pending import WAIT_DEFAULT_S
# the tools the MCP surface no longer offers, kept in gpu_ops beside the other MCP names so the
# key gate's hint (validate.keys_hint) reads them without importing this module
from .gpu_ops import RETIRED  # noqa: F401
from . import mcp_build_first as build_first
from .mcp_versions import (  # noqa: F401
    _artifact_arch, brief_build_reply, _dispatch, EDITS_MAX_BUILT, _INCLUDE, _match_count,
    _MATCH_COUNT_CAP, _previous_tree, _reapply_inline_sass, _runnable_status, _tool_get_version,
    _tool_propose_version)

# protocol revisions this binding knows; the newest is offered for anything else
_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

# The binding's own keys, taken by every tool and seen by no op. ``timings: true`` keeps a reply's
# stage-timing block whole (several KB); it is listed only on TIMINGS_TOOLS, since tools/list is
# every session's cost.
MAX_BYTES_KEY = "max_bytes"
TIMINGS_KEY = "timings"
H5_READ_KEY = "h5_read"
TIMINGS_TOOLS = ("propose_version", "run", "kernel_new", "ktime", "plan")
# Defaults this binding gives a key the caller leaves out, where the web UI needs the heavy form
# and an agent the light one; an explicit value always wins.
MCP_DEFAULTS = {
    # 250 KB-1.1 MB of Chrome trace for the UI's Perfetto button
    "compile_advisor": {"trace": False},
    # 'both' repeats the report as JSON: about 3x the text an agent reads
    "ktime_report": {"format": "text"},
    # the tab downloads 1024 records of 32 lanes as columns (about 160k tokens)
    "sass_trace": {"limit": 64, "format": "rows", "document": False},
    # Answers within wait_s, else pending with an id. Inputs are reproducible seeds, and reading a
    # big one back staged 32 MB for nothing; the UI offers an inputs readback, so HTTP keeps both.
    "sassrun": {"wait_s": WAIT_DEFAULT_S, "capture": "outputs"},
    "sass_trace_get": {"limit": 64, "format": "rows", "document": False},
    "compare": {"format": "text"},
    # the two source listings repeat what the agent sent (tens of KB)
    "trace_explain": {"sources": False},
    # 1000 rows are ~135k tokens: the newest 50 as TSV, per-GPU summaries on top
    "bench_ledger": {"format": "text", "limit": 50},
    # ~220 B a row: an agent reads the 50 hottest as TSV, and the reply says what was cut
    "profile_source": {"format": "text", "top": 50},
    # a long profile or ktime outlived the client's timeout while the serve ran on
    "profile": {"wait_s": WAIT_DEFAULT_S},
    "ktime": {"wait_s": WAIT_DEFAULT_S},
    "bench_pair": {"wait_s": WAIT_DEFAULT_S},
    "climb": {"wait_s": WAIT_DEFAULT_S},
}
# Defaults that yield to the kernel's launch plan too: sent as the op's ``_default_<key>`` seam,
# read after the request and the plan.
MCP_PLAN_YIELDS = {"sassrun": ("capture",)}


def with_mcp_defaults(op: str, args: dict) -> dict:
    """``args`` with this binding's defaults for ``op``; a plan-yielding one rides as ``_default_<key>``."""
    out = {**MCP_DEFAULTS.get(op, {}), **args}
    for key in MCP_PLAN_YIELDS.get(op, ()):
        if key not in args and key in out:
            out["_default_" + key] = out.pop(key)
    return out


# What an agent reads first. Claude Code keeps only about the first 2 048 characters of a server's
# instructions, so this stays under INSTRUCTIONS_MAX_CHARS and the profile line and deployment
# notes come after it. Every tool named here exists.
INSTRUCTIONS = """\
KernelScope builds CUDA kernels (SASS mapped to source) and runs them via KernelBox.
Start: help {topic: "start"}; list_kernels lists kernels; kernel_new {name, template, gpu_type} creates one; plan {name, function, comments: true} explains a plan.
Loop: 1. Build: propose_version {name, source, gpu_type}. 2. Plan: plan {name, function, source: "<toml>"}. 3. Time: run {name, function, bench: true}. 4. Bottlenecks: sass_diagnose, ktime {name, function, quick: true, summary_only: true} (ktime {check: true} first; Blackwell reg cap: capture_mode "direct"), sass_trace, profile. 5. Edit: __sass__ blocks (check with sass_check) and inline_sass, or sass_textedit. 6. Compare: run {name, function, compare: true, patch_id, ref: "ref" (pin)|"stated"|"v_…"} A/Bs vs it (ref_set {clear: true} unpins; expected: false skips [expected]); no ref: original.
Build/read SASS here, not nvcc/nvdisasm: sass_range {name, function, opcodes: true}, sass_provenance {by: "line"}. Read help {topic: "sm120"} (RTX 5070/PRO 6000), help {topic: "sm100a"} + help {topic: "b200"} (B200/B300), help {topic: "sass"} before writing SASS.
Check execution.gpu_type in status. Use one gpu_type for the build and all GPU calls.
Runs past wait_s (45 s) return pending + id; run_result {id, wait_s: 45} waits (run_status: progress).
Replies take detail "brief"/"standard"/"full". Past max_bytes (default 65536) a reply outlines with page.handle for get_page.
Refusals are {ok: false, code, error, hint}: follow the hint.
More: help {topic}: keys, results, lenses, inline_sass, inline_sass_reference, inline_sass_refusals, sass_atlas, sm120, sm100a, b200, vsass, loop, speed, plans, defines, plan_keys, fills, climb, sides, code_cold, tools, tutorials, deployment."""
INSTRUCTIONS_SASS = """\
KernelScope Inline SASS optimization profile (?profile=sass): compact menu (~30 tools; connect to /mcp for all loop tools).
1. Baseline & Ceiling: propose_version {name, source, gpu_type, detail: "brief"} (on __sass__, runnable id is working.patch_version / working.state, NOT top-level version_id); bench_pair {name, a: {function, version_id}, b: {function, version_id}, bench: true, outputs: "same", rounds: 8, gpu_type, boundary} (never mix version_id and patch_id in one side).
2. Diagnose First: sass_diagnose {name, function} & sass_banks {name, function, suggest: true} rank floors, bank parity, and sass_atlas recipe IDs (NO gpu_type/base on CPU SASS tools). Inspect with ktime, sass_pipe, sass_range, sass_deps, sass_trace, profile, profile_source.
3. Verify Before Building: isa_skim {op/line/recipe, arch}, sass_atlas {chapter: "startup", arch}, and sass_check {lines, arch, reg_cap} (<50ms). Follow recipes and test outputs: "same" directly rather than skipping over unverified precision guesses.
4. Edit & Schedule: __sass__(in(a), in(b)) via propose_version/inline_sass (no .B0 on byte 0; D0 for .64/DFMA; keep constants inside __sass__, not loop in()), kbox_reschedule {sched: "nvidia_mimicry"}, or sass_textedit with ctrl: {"spans": true, "mode": "pins"} & edits (no gpu_type; S0 and S12..S15 require Y). Track via state, sass_diff, patch_history, checkout.
Guides: help {topic: "sm120"} (RTX 5070/PRO 6000), help {topic: "sm100a"}, help {topic: "b200"}, help {topic: "sass"}, help {topic: "inline_sass"}, help {topic: "sass_atlas", name: "startup"}."""
# The same opening for a cpu-only server (KG_CPU_ONLY): no run in the loop, and the GPU tools
# are not listed. Every tool named here exists.
INSTRUCTIONS_CPU_ONLY = """\
KernelScope builds CUDA kernels into artifacts (SASS mapped to source). This server is cpu-only: it builds, splits and edits SASS, and refuses any GPU request (code cpu_only). A key not in a tool's inputSchema or help topic keys is refused (unknown_key).
Start: list_kernels shows the kernels here. help {topic: "tutorials"} lists the shipped walkthroughs. kernel_new {name, template, gpu_type} makes a kernel for the arch of gpu_type (or arch).
Loop: 1. Build with propose_version {name, source, gpu_type}. 2. Read the SASS with sass_range, sass_deps, sass_pipe, sass_banks, and sass_diagnose. 3. Verify with isa_skim and sass_check, then edit with __sass__ blocks and inline_sass, or with sass_textedit (read help {topic: "sass"}, help {topic: "sm120"}, help {topic: "sm100a"} first). 4. Compare versions with sass_diff. Recorded results read back with bench_ledger, ktime_get, sass_trace_get, trace_get and profile_get.
propose_version takes detail "standard" (the default: brief, then every fact, bulk cut), "brief" or "full".
Past max_bytes (default 65536) a reply is an outline with page.handle for get_page, and 0 sends it whole, up to 4 MiB.
Refusals are {ok: false, code, error, hint}: branch on code and follow the hint.
More: help {topic} with topic keys, results (paging), lenses (UI panes' tools), inline_sass and inline_sass_reference (__sass__ blocks), sass_atlas, vsass (virtual registers), fills, tools (what this menu leaves out), deployment."""
INSTRUCTIONS_MAX_CHARS = 1800


def instructions_text() -> str:
    """The opening an agent reads for this server's mode."""
    from rsi_core import serve_mode as _serve_mode
    return INSTRUCTIONS_CPU_ONLY if _serve_mode.cpu_only() else INSTRUCTIONS


def listed_tools(tools: list) -> list:
    """The tools a client sees: a cpu-only server leaves out the ones that only run on a GPU (they
    stay callable, and refuse)."""
    from rsi_core import serve_mode as _serve_mode
    if not _serve_mode.cpu_only():
        return tools
    from . import gpu_ops as _gpu_ops
    return [t for t in tools if t["name"] not in _gpu_ops.GPU_OPS
            and _gpu_ops.MCP_NAMED_OPS.get(t["name"]) not in _gpu_ops.GPU_OPS]
# initialize's whole text stays under this; help {topic: "deployment"} has the notes whole
INITIALIZE_MAX_CHARS = 2000

# The tools that start a GPU job, which Modal bills by the second, and when, for one that does only
# for some arguments (gpu_ops.gpu_use decides; cx.py's gpu_call gates the same calls). tools/list
# says so at the start of each description, and in the MCP annotations.
GPU_JOBS = {
    "run": "unless dry_run", "project_run": "unless dry_run", "project_trace": None, "profile": None,
    "trace": "unless plan_only", "sass_trace": "unless plan_only or dry_run", "sass_capture": None,
    "crossval": None, "ref_compare": None, "bench_pair": None, "sweep": None, "compileiq_start": None,
    "compileiq_validate": None, "ktime": "unless check, plan_only or dry_run",
    "propose_version": "with early_run", "inline_sass": "with run", "sass_textedit": "with run",
    "climb": "with action init or try",
}
# Tools that change nothing, so a client may call them in parallel or repeat one. run_result marks
# a run collected and exp_tree's select moves the branch point, so they are not.
READ_ONLY = frozenset({
    "help", "status", "get_page", "list_kernels", "artifact_slice", "run_status",
    "runs", "patches", "sass_check", "sass_range", "sass_deps",
    "sass_diff", "sass_provenance", "sass_atlas", "isa_skim", "ktime_get", "trace_get", "trace_list", "profile_get", "sweep_get", "sweep_list", "comparison_get",
    "h5_list", "h5_meta", "h5_slice", "h5_stats",
})
# Tools that delete or stop something.
DESTRUCTIVE = frozenset({"kernel_delete", "project_delete", "cancel", "gpu_queue_cancel", "reset",
                         "workspace_free", "compileiq_cancel"})


def advertised(tool: dict) -> dict:
    """A tools/list entry: the catalog's, with the MCP annotations and, where the tool can start a
    GPU job on this server, a description that says so first."""
    from rsi_core import serve_mode as _serve_mode
    name = tool["name"]
    if name in READ_ONLY:
        notes = {"readOnlyHint": True}
    elif name in DESTRUCTIVE or name in GPU_JOBS:
        # A build can replace the current version and a run the saved launch settings, so
        # the protocol's default, that a tool may be destructive, stands.
        notes = {"readOnlyHint": False}
    else:
        return tool
    out = dict(tool, annotations=notes)
    if name in GPU_JOBS and not _serve_mode.cpu_only():
        when = GPU_JOBS[name]
        out["description"] = (f"GPU job (costs money on Modal){' ' + when if when else ''}. "
                              + tool["description"])
    return out


# The tool menus a client picks by URL (``/mcp?profile=<name>``). With no profile a client gets the
# default menu: the optimization loop, a read for each pane of the web page, and every tool that is the
# only path to its answer. ``all`` lists every tool. Every tool stays
# callable on any connection, and help {topic: "tools"} names the ones a menu leaves out.
DEFAULT_MENU = (
    # start and the session
    "help", "status", "cancel", "get_page", "list_kernels", "get_version", "kernel_new",
    "kernel_delete", "agent_workspace", "artifact_slice",
    # builds and projects
    "propose_version", "source_preprocessed", "import_ir", "project_save", "project_build",
    "project_entries", "project_load", "project_run", "project_trace",
    # plans, runs and references
    "plan", "plan_generate", "plan_eval", "launch_spec", "launch_preview", "run", "run_status",
    "run_result", "gpu_queue_cancel", "runs", "bench_ledger", "bench_pair", "sweep", "sweep_get",
    "sweep_list",
    "climb",
    "power_get", "ref_set", "ref_config", "ref_compare",
    # measuring
    "ktime", "ktime_diff", "ktime_get", "ktime_marks", "ktime_query", "ktime_report", "sass_trace",
    "sass_trace_get", "trace", "trace_get", "trace_diff", "trace_explain", "trace_list", "profile",
    "profile_diff", "profile_get", "profile_source",
    # reading and editing SASS
    "sass_pipe", "sass_pipes", "sass_banks", "sass_atlas", "isa_skim", "sass_diagnose", "sass_check",
    "sass_range", "sass_deps", "sass_diff", "sass_provenance",
    "latency_recompute", "sass_textedit", "inline_sass", "inline_sass_ref", "inline_sass_words",
    "inline_sass_optimize", "kbox_reschedule",
    "patches", "patch_history",
    # history
    "exp_tree", "state", "checkout", "checkout_repair", "diff", "compare", "comparison_get",
    "sass_capture",
    # output files
    "h5_list", "h5_meta", "h5_slice", "h5_stats", "h5_diff", "h5_accuracy", "numscope_diff",
)
# CompileIQ needs an optional package that installations may leave out, so the default menu lists
# these only where the package is (compileiq_listed); they stay callable everywhere.
COMPILEIQ_TOOLS = (
    "compileiq_servers", "compileiq_start", "compileiq_status", "compileiq_result",
    "compileiq_cancel", "compileiq_list", "compileiq_validate", "compileiq_apply",
)
# Compact optimization menu (~23 core tools, cutting tools/list schema overhead by ~65%) for Inline SASS tuning agents
SASS_MENU = (
    "help", "status", "get_page", "get_version", "propose_version",
    "run", "run_status", "run_result", "bench_pair", "ref_compare", "ktime",
    "profile", "profile_source", "sass_trace",
    "sass_diagnose", "sass_check", "sass_pipe", "sass_banks", "sass_range",
    "sass_deps", "sass_diff", "sass_provenance",
    "sass_textedit", "inline_sass", "inline_sass_words", "kbox_reschedule", "sass_atlas", "isa_skim",
    "checkout", "patch_history", "state",
)
PROFILES = {"default": DEFAULT_MENU, "sass": SASS_MENU, "all": None}
# ``core`` named a smaller menu before the default existed; its URLs get the default now
PROFILE_ALIASES = {"core": "default"}


def _deployment_notes() -> str:
    """The operator's notes for every agent at ``initialize`` (env KSCOPE_MCP_NOTES, at most 4 KB)."""
    import os
    return (os.environ.get("KSCOPE_MCP_NOTES") or "").strip()[:4096]


_NOTES_MORE = ' ... (all of it: help {topic: "deployment"})'


def _cut_notes(notes: str, room: int) -> str:
    """``notes`` whole when they fit, else cut at a sentence (or word) end with a pointer."""
    if len(notes) <= room:
        return notes
    keep = notes[:max(0, room - len(_NOTES_MORE))]
    cut = max(keep.rfind(". "), keep.rfind("; "))
    if cut < len(keep) // 2:
        cut = keep.rfind(" ")
    return (keep[:cut + 1] if cut > 0 else keep).rstrip() + _NOTES_MORE


# What a connection that sent a bearer token and is still nobody (principal.anonymous_bearer) is told:
# one line of initialize's instructions, and status's ``connection``. An agent connected through
# the repo's .mcp.json with KERNELSCOPE_MCP_TOKEN unset (and no agent.token for its headersHelper to send the
# box's own serve) was never told, and tried checkout 23 times of 23.
_ANON_WHY = {"empty": "its bearer token is empty",
             "unlisted": "this serve lists no agent token equal to its bearer token"}
ANON_LINE = {"empty": "This connection is anonymous (empty bearer token): checkout refuses it; status says more.",
             "unlisted": "This connection is anonymous (unlisted bearer token): checkout refuses it; status says more."}


def anonymous_connection(why: str) -> str:
    """status's ``connection`` for an anonymous connection (principal.anonymous_bearer's ``why``)."""
    return (f"anonymous (principal unknown), because {_ANON_WHY[why]}. checkout refuses an anonymous "
            "caller (code person_only); with an agent token, checkout gives the agent its own copy of a "
            "kernel (a project target's checkout stays a person's). For an Everything deployment, regenerate "
            "the MCP settings with uv run cx.py --studio config and reconnect. Keep the "
            "installation file private. For a local Linux studio, run uv run cx.py "
            "--config \"$CX_CONFIG\" --studio config using the session path from local.py.")


def initialize_instructions(profile: Optional[str] = None, listed=None,
                            anonymous: Optional[str] = None) -> str:
    """INSTRUCTIONS, the profile's line, an anonymous connection's line (``anonymous``, from
    principal.anonymous_bearer), then the deployment notes cut to fit INITIALIZE_MAX_CHARS."""
    from rsi_core import serve_mode as _serve_mode
    if profile == "sass" and not _serve_mode.cpu_only():
        text = base = INSTRUCTIONS_SASS
    else:
        text = base = instructions_text()
    if listed is not None:
        # A property such as compare: true is a run argument, not a named tool.
        named = sorted(t["name"] for t in tool_catalog()
                       if t["name"] not in listed
                       and re.search(rf"\b{re.escape(t['name'])}\b(?!\s*:)", base))
        # both counts are of the tools a client sees (listed_tools hides the GPU tools on a cpu-only server)
        shown = [t["name"] for t in listed_tools(tool_catalog())]
        text += (f"\nThe {profile} menu lists {len(set(listed) & set(shown))} of the {len(shown)} tools"
                 + (f" (not {', '.join(named)}, though named above)" if named else "")
                 + ', and help {topic: "tools"} names the rest. Every tool stays callable by name; '
                 '/mcp?profile=all (cx.py --all-tools) lists them all.')
    if anonymous:
        text += "\n" + ANON_LINE[anonymous]
    notes = _deployment_notes()
    head = "\n\nThis deployment: "
    room = INITIALIZE_MAX_CHARS - len(text) - len(head)
    # the anonymous line can leave no room for even the pointer: the instructions' last line names
    # help {topic: "deployment"}, which serves the notes whole
    if notes and (len(notes) <= room or room >= len(_NOTES_MORE)):
        text += head + _cut_notes(notes, room)
    return text


_COMPILEIQ_LISTED = None


def compileiq_listed() -> bool:
    """Whether this server can run CompileIQ campaigns, so that the default menu lists its tools:
    the optional package is installed here, or the deployment installs it in its KernelBox image
    (KBOX_MCP_COMPILEIQ). Read once per process, from package metadata and the environment only."""
    global _COMPILEIQ_LISTED
    if _COMPILEIQ_LISTED is None:
        try:
            from kernelbox import compileiq
            from kernelbox.mcp import settings
            _COMPILEIQ_LISTED = (bool(compileiq.capabilities().get("available"))
                                 or bool(settings.env_value("compileiq")))
        except Exception:
            _COMPILEIQ_LISTED = False
    return _COMPILEIQ_LISTED


def default_menu() -> tuple:
    """The tools /mcp lists with no profile: DEFAULT_MENU, and CompileIQ's where it can run."""
    return DEFAULT_MENU + COMPILEIQ_TOOLS if compileiq_listed() else DEFAULT_MENU


def _profile_of(handler):
    """``(name, tools or None, None)`` from the request's ``?profile=`` (the default menu without
    one), or ``(None, None, error)``."""
    from urllib.parse import parse_qs, urlsplit
    q = parse_qs(urlsplit(getattr(handler, "path", "") or "").query)
    name = (q.get("profile") or ["default"])[0]
    name = PROFILE_ALIASES.get(name, name)
    if name not in PROFILES:
        return None, None, (f"unknown tool profile {name!r}: " + " or ".join(sorted(PROFILES)))
    return name, default_menu() if name == "default" else PROFILES[name], None


def _obj_schema(props: dict = None, required=None) -> dict:
    out = {"type": "object", "properties": props or {}}
    if required:
        out["required"] = list(required)
    return out


# Type only: its range and clamp are written once, in INSTRUCTIONS, so nothing a schema leaves
# unsaid refuses.
_MAX_BYTES_SCHEMA = {"type": "integer"}


def _with_max_bytes(schema: dict, tool: str) -> dict:
    """``schema`` plus the binding's own keys; an op may never take one itself (the binding pops it)."""
    from .mcp_brief import DETAIL_KEY, DETAIL_LEVELS, detail_tools
    props = schema.get("properties", {})
    for key, what in ((MAX_BYTES_KEY, "reply cap (mcp_binding MAX_BYTES)"),
                      (TIMINGS_KEY, "stage-timing switch (mcp_binding TIMINGS_KEY)"),
                      (DETAIL_KEY, "reply level (mcp_brief DETAIL_KEY)")):
        assert key not in props, (
            f"tool {tool!r} takes its own {key!r}: that key is the MCP "
            f"binding's {what}; rename the op's key")
    extra = {MAX_BYTES_KEY: _MAX_BYTES_SCHEMA}
    if tool in TIMINGS_TOOLS:
        extra[TIMINGS_KEY] = {"type": "boolean", "default": False}
    if tool in detail_tools():
        extra[DETAIL_KEY] = {"enum": list(DETAIL_LEVELS)}
    return dict(schema, properties={**props, **extra})


# Every op takes these dispatcher keys (validate.TRANSPORT_KEYS), so help {topic: "keys"} documents
# them once and tools/list leaves them out of each op tool's schema, which saves about 7 KB of the
# default menu. A call still takes them. boundary stays listed, since an agent picks a GPU server
# with it, and so it also marks the tools that take the other three.
MCP_UNLISTED_KEYS = ("lock_wait", "req_id", "cancel_id")
# Keys every tool takes, because agents are told to pass boundary on every call. A named
# tool that dispatches nothing (help, status, artifact_slice, ...) checks the name as every op does,
# then drops it. Its schema does not list it, since that would say the tool sends work there, and
# clients (Claude Code among them) send a key a schema leaves out.
EVERY_TOOL_KEYS = ("boundary",)


def _op_schema(op: str) -> dict:
    """An op's inputSchema with the defaults this binding gives it, without MCP_UNLISTED_KEYS."""
    from . import op_schemas
    schema = op_schemas.schema_for(op)
    schema = dict(schema, properties={k: v for k, v in schema["properties"].items()
                                      if k not in MCP_UNLISTED_KEYS})
    if op in MCP_DEFAULTS:
        props = dict(schema["properties"])
        for key, value in MCP_DEFAULTS[op].items():
            props[key] = dict(props[key], default=value)
        schema = dict(schema, properties=props)
    return schema


def tool_catalog() -> list:
    """The named adapters plus every op in the op table, built fresh per call so a stubbed table shows."""
    from . import _OPS
    from . import op_schemas
    from .mcp_help import TOPICS
    tools = []
    for name, spec in _NAMED.items():
        assert name not in _OPS, (
            f"named MCP tool {name!r} collides with an op-table op — "
            "rename one; the table is the single source of truth")
        schema = spec.get("inputSchema") or _op_schema(spec["op"])
        if name == "help":
            props = dict(schema["properties"])
            props["topic"] = dict(props["topic"], enum=list(TOPICS))
            schema = dict(schema, properties=props)
        if name == "propose_version":
            # "brief" is the old spelling of detail "brief" (true) / "full" (false)
            props = dict(schema["properties"])
            props["brief"] = {"type": "boolean"}
            props["edits"] = {"type": "array", "items": {"type": "object"},
                              "description": "[{old, new}]: each old matches once; "
                                             "edits the current version, not with source"}
            props["base_version"] = {"type": "string",
                                     "description": "with edits: the version of name to edit"}
            schema = dict(schema, properties=props)
        tools.append({"name": name, "description": spec["description"],
                      "inputSchema": _with_max_bytes(schema, name)})
    for name, (fn, _herm) in sorted(_OPS.items()):
        if name in RETIRED:
            continue
        tools.append({
            "name": name,
            "description": op_schemas.summary(name, fn),
            "inputSchema": _with_max_bytes(_op_schema(name), name),
        })
    return tools


def _named_args(handler, name: str, args: dict):
    """``(args, None)`` for a named adapter, less the EVERY_TOOL_KEYS its schema does not take,
    or ``(None, refusal)``: such an adapter takes exactly its schema's properties and those keys."""
    from .validate import refuse
    spec = _NAMED[name]
    if "op" in spec:
        return args, None
    allowed = sorted(set(spec["inputSchema"]["properties"]) | set(EVERY_TOOL_KEYS))
    unknown = sorted(k for k in args if k not in allowed and not str(k).startswith("_"))
    if unknown:
        return None, refuse(400, "request", "unknown_key",
                            f"{name}: unknown argument(s) {unknown}",
                            hint=f"tools/list names every argument of {name}",
                            detail={"unknown": unknown, "allowed": allowed})
    refusal = handler.server.boundary_refusal(args) if "boundary" in args else None
    if refusal is not None:
        return None, refusal
    keep = spec["inputSchema"]["properties"]
    return {k: v for k, v in args.items() if k not in EVERY_TOOL_KEYS or k in keep}, None


_KERNELS_MAX = 5000


def _list_kernels_filters(args: dict):
    """``(filters, None)`` or ``(None, refusal)``."""
    want, query, arch = args.get("project"), args.get("query"), args.get("archived")
    contains = args.get("contains")
    limit, offset, docs = args.get("limit", _KERNELS_MAX), args.get("offset", 0), args.get("docs", False)
    sort = args.get("sort", "name")
    if sort not in _KERNELS_SORTS:
        return None, _bad("'sort' must be one of " + ", ".join(_KERNELS_SORTS))
    if want is not None and not isinstance(want, str):
        return None, _bad("'project' must be a project id string (or scratch)")
    if query is not None and not isinstance(query, str):
        return None, _bad("'query' must be a string: a substring of any name")
    if contains is not None and not isinstance(contains, str):
        return None, _bad("'contains' must be a string: text a kernel's source holds")
    if arch is not None and not isinstance(arch, bool):
        return None, _bad("'archived' must be true (only archived) or false (only live)")
    if not isinstance(docs, bool):
        return None, _bad("'docs' must be true (with the doc texts and notes) or false")
    for key, v, low, high in (("limit", limit, 1, _KERNELS_MAX), ("offset", offset, 0, None)):
        if isinstance(v, bool) or not isinstance(v, int) or v < low \
                or (high is not None and v > high):
            return None, _bad(f"'{key}' must be an integer >= {low}"
                              + (f" and <= {high}" if high else ""))
    return (want, (query or "").lower(), arch, limit, offset, docs, sort, contains), None


_KERNELS_SORTS = ("name", "modified", "created")


def _dates(row: dict) -> dict:
    """A subjects row's ``created_ns`` and ``modified_ns``, the keys it has (serve/subjects.py ``_date_rows``)."""
    return {k: row[k] for k in ("created_ns", "modified_ns") if k in row}


def _tool_list_kernels(handler, args: dict) -> Tuple[int, dict]:
    filters, refusal = _list_kernels_filters(args)
    if refusal is not None:
        return refusal
    want, query, archived, limit, offset, docs, sort, contains = filters
    sub = handler.server.subjects_payload()
    # the doc texts, sent once: a project's notes by project, a doc by artifact name
    notes, doc_of = {}, {}
    rows = []
    for proj in sub.get("projects") or []:
        if want is not None and proj.get("id") != want:
            continue
        notes[proj.get("id")] = proj.get("notes")
        base = {"project": proj.get("id"), "project_name": proj.get("name"),
                "category": proj.get("category"),
                "archived": bool(proj.get("archived"))}
        for tgt in proj.get("targets") or []:
            doc_of[tgt.get("artifact_name")] = tgt.get("doc")
            kernels = tgt.get("kernels") or []
            for k in kernels:
                qn = k.get("qualified_name") if isinstance(k, dict) else k
                rows.append({
                    **base, "target": tgt.get("id"),
                    "artifact_name": tgt.get("artifact_name"),
                    "kernel": qn,
                    "symbol": (k.get("symbol")
                               if isinstance(k, dict) else None),
                    "demangled": (k.get("demangled")       # what the UI's picker shows
                                  if isinstance(k, dict) else None),
                    "status": tgt.get("status"),
                    "version_id": tgt.get("version_id"), **_dates(tgt),
                })
            if not kernels:
                rows.append({**base, "target": tgt.get("id"),
                             "artifact_name": tgt.get("artifact_name"),
                             "kernel": None, "symbol": None,
                             "status": tgt.get("status"),
                             "version_id": tgt.get("version_id"), **_dates(tgt)})
        if not proj.get("targets"):
            # a saved project with no build target yet (a project@1 document): still findable
            rows.append({**base, "target": None, "artifact_name": None, "kernel": None,
                         "symbol": None, "status": None, "version_id": None})
    if want in (None, "scratch"):
        from ..catalog_heads import kernel_of_file
        for e in sub.get("scratch") or []:
            if isinstance(e, dict):
                # A multi-file build keeps its main file's stem in "kernel" (catalog_heads._picker_row), so
                # it goes by its file's name, as the picker shows it. An import's file is not its name.
                name = (not e.get("origin") and kernel_of_file(e.get("file"))) or e.get("kernel")
                row = {"project": "scratch", "category": None,
                       "archived": bool(e.get("archived")), "target": None,
                       "artifact_name": name,
                       "kernel": name, "symbol": None,
                       "functions": e.get("functions"),
                       # names too long for the list are left out (subjects.FN_NAMES_MAX_BYTES): say so, and how many
                       **({"functions_cut": True, "n_functions": e.get("n_functions")}
                          if e.get("functions_cut") else {}),
                       "status": "built" if e.get("file") else None,
                       "version_id": None, **_dates(e)}
                if e.get("tags"):
                    row["tags"] = e.get("tags")
                # an import's file is not its kernel's name (imp__<subject>.json)
                row["_file"] = e.get("file")
                # a picker row's doc is cut short, so a project target's whole doc stays
                doc_of[name] = doc_of.get(name) or e.get("doc")
                rows.append(row)
    _runnable_status(handler.server, rows)
    if archived is not None:
        rows = [r for r in rows if r["archived"] is archived]
    if query:
        def names(r):
            # a cut row's names are left out of the answer for size, but the listing's memo has them whole
            fns = handler.server.subjects.cut_functions(r["_file"]) if r.get("functions_cut") \
                else r.get("functions") or []
            return [r.get(k) for k in ("project", "project_name", "category", "target",
                                       "artifact_name", "kernel", "symbol",
                                       "demangled")] + fns
        rows = [r for r in rows if any(isinstance(n, str) and query in n.lower() for n in names(r))]
    if sort != "name":
        # newest first; a row with no date keeps its place after every dated one (sorted() is stable)
        rows = sorted(rows, key=lambda r: -r.get(sort + "_ns", 0))
    found = None
    if contains is not None:
        # the page's text search, on this listing's kernels in its order (serve/textsearch_ops.py), so its first 50
        # are the first in that order, each by the name its store keeps it under: a scratch row's file (an
        # import's is not its kernel's name), a target's artifact. Past textsearch.NAMES_MAX kernels the rest
        # are left unsearched and counted.
        from .. import textsearch
        from .textsearch_ops import text_search

        def stored(r):
            f = r.get("_file")
            n = f[:-len(".json")] if isinstance(f, str) and f.endswith(".json") else r.get("artifact_name")
            return n if isinstance(n, str) and n else None
        names = list(dict.fromkeys(n for n in map(stored, rows) if n))
        status, found = text_search(handler.server.data_dir, contains, names[:textsearch.NAMES_MAX]) if names \
            else (200, {"ok": True, "kernels": [], "searched": 0, "of": 0, "cut": False, "timed_out": False})
        if not found.get("ok"):
            return status, found
        hit = {k["name"]: {key: k[key] for key in ("hits", "more") if key in k} for k in found["kernels"]}
        found = {key: found[key] for key in ("searched", "of", "cut", "timed_out", "skipped") if key in found}
        if len(names) > textsearch.NAMES_MAX:
            found["not_searched"] = len(names) - textsearch.NAMES_MAX
        rows = [dict(r, matches=hit[stored(r)]) for r in rows if stored(r) in hit]
    total = len(rows)
    page = rows[offset:offset + limit]
    from .. import items
    from ..versions import alias_version_id
    data_dir = getattr(handler.server, "data_dir", None)
    for r in page:
        alias = r.pop("_file", None)
        if data_dir and r["version_id"] is None and r.get("status") == "built" \
                and isinstance(alias, str) \
                and alias.endswith(".json") and _sanitize_name(alias[:-5]) == alias[:-5]:
            # the built version, as get_version {id: <artifact name>} resolves it
            with contextlib.suppress(items.ItemError):
                r["version_id"] = alias_version_id(data_dir, alias)
    out = {"ok": True, "stage": "done", "kernels": page, "total": total, "offset": offset}
    if docs:
        # the free text a listing is mostly made of, once per project and artifact on this page
        out["docs"] = {"notes": {r["project"]: notes[r["project"]] for r in page
                                 if notes.get(r["project"])},
                       "doc": {r["artifact_name"]: doc_of[r["artifact_name"]] for r in page
                               if doc_of.get(r["artifact_name"])}}
    if found is not None:
        out["contains"] = found
    if offset + len(page) < total:
        out["next_offset"] = offset + len(page)
    return 200, out


def _tool_run(handler, args: dict) -> Tuple[int, dict]:
    # a run not done within wait_s answers pending (serve/run_pending.py)
    return _dispatch(handler, "sassrun", with_mcp_defaults("sassrun", args))


# /mcp status answers what is happening and what just failed first; the static tables only with
# ``full: true`` (the full status ran past 8 KB, its op log last, where a cut reply loses it).
STATUS_SLIM_KEYS = ("ok", "schema", "version", "busy", "arch", "allow_run")
STATUS_OPS_SHOWN = 6
STATUS_ERRORS_SHOWN = 3
STATUS_ERROR_CHARS = 120
STATUS_FASTLOAD_WAIT_S = 1.0     # wait for an op worker's first sass_fastload answer
STATUS_QUEUE_SHOWN = 3
STATUS_QUEUE_STALE_MS = 10_000   # an older GPU-queue snapshot says its age in words
STATUS_QUEUE_WAIT_S = 1.0        # wait for a GPU-queue read when the snapshot is older, or stale
STATUS_LANES_SHOWN = 4
# no ``hint``: it names repo docs an MCP-only agent cannot open (status {full: true} keeps it)
_EXEC_SLIM = ("configured", "boundary_name", "gpu_type", "runs_on", "runs_on_why", "configured_why")
# the queue block without KernelBox's scheduler tables, which took about 500 bytes of the budget
_QUEUE_SLIM = ("shown", "pending", "cpu_only", "error", "boundary", "age_ms", "totals", "hidden")
# what an agent acts on: gpu_queue_cancel's id, whether a cancel would work, and what the row waits for
# (submission_id ties a row to the run_status a pending run gave), and why an ended call still
# holds a slot (ended_why, with state "stopping" for one Modal never placed)
_QUEUE_ROW_SLIM = ("id", "submission_id", "tool", "state", "items", "mine", "cancellable", "cancelling", "abandoned",
                   "ended_why", "position", "waiting_for", "waiting_ms", "running_ms")
STATUS_BUDGET_BYTES = 3 * 1024
STATUS_NAME_CHARS = 80           # a name, stage or code in an error row: a pasted name once ran to kilobytes
STATUS_WARNING_CHARS = 300       # the deployment notes' storage_warning, said whole by status {full: true}
# What a reply over the budget gives up, in order: the queue's and lanes' rows down to one, the blocks that only
# describe the serve, then every row, each leaving its count in <key>_more. Failures go last. None drops the key.
# "names" keeps the failing health blocks' names without their words.
_STATUS_SHED = ((("locality",), None), (("gpu_queue", "entries"), 1), (("lanes", "pending"), 1), (("lanes", "active"), 1),
                (("ops",), 3), (("arch_support",), None), (("sass_fastload",), None), (("build",), None),
                (("health",), "names"),
                (("lanes", "pending"), 0), (("lanes", "active"), 0), (("ops",), 0), (("gpu_queue", "entries"), 0),
                (("errors",), 1))


def _cut_words(text, n: int):
    if not isinstance(text, str):
        return text
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _op_line(r: dict) -> str:
    """One op-log record as a line: time op name ok|FAIL stage [code]."""
    def cut(key):
        v = r.get(key)
        return None if v in (None, "") else _cut_words(str(v), STATUS_NAME_CHARS)
    cells = [r.get("time"), r.get("op"), cut("name") or "-", "ok" if r.get("ok") else "FAIL", cut("stage"),
             cut("code")]
    return " ".join(str(c) for c in cells if c not in (None, ""))


STATUS_HEALTH_CHARS = 120


def _cap_prefix(flag: str) -> str:
    """``asm_available`` -> ``asm_``; ``available`` -> ``""``."""
    return flag[:-len("available")]


def _failing_blocks(st: dict) -> dict:
    """``{block: {error?, unavailable?, why?, checking?}}`` for every status block that says
    something is wrong or not yet known; a false flag whose probe has not answered is ``checking``,
    never ``unavailable``."""
    out = {}
    for k, v in st.items():
        if not isinstance(v, dict) or k in ("execution", "lanes", "gpu_queue"):
            continue
        row = {}
        if v.get("error"):
            row["error"] = _cut_words(str(v["error"]), STATUS_HEALTH_CHARS)
        flags = sorted(f for f, x in v.items()
                       if (f == "available" or f.endswith("_available")) and x is False)
        checking = [f for f in flags if v.get(_cap_prefix(f) + "checking") is True]
        off = [f for f in flags if f not in checking]
        if off:
            row["unavailable"] = off
            pending_why = {_cap_prefix(f) + "unavailable_why" for f in checking}
            why = next((x for f, x in sorted(v.items())
                        if f.endswith("why") and f not in pending_why
                        and isinstance(x, str) and x), None)
            if why:
                row["why"] = _cut_words(why, STATUS_HEALTH_CHARS)
        if checking:
            row["checking"] = checking
        if row:
            out[k] = row
    return out


def _queue_row(row):
    """A queue row as the slim status says it. A false flag or a zero time is what its absence means."""
    if not isinstance(row, dict):
        return row
    return {k: row[k] for k in _QUEUE_ROW_SLIM if row.get(k) not in (None, False, 0)}


def status_annotate(out):
    """The slim status as the reply path annotates it (deployment_notes.annotate), with its storage_warning cut."""
    from .deployment_notes import annotate
    out = annotate("status", out)
    warn = out.get("storage_warning") if isinstance(out, dict) else None
    if isinstance(warn, str) and len(warn) > STATUS_WARNING_CHARS:
        out = dict(out, storage_warning=_cut_words(warn, STATUS_WARNING_CHARS))
    return out


def _as_sent(out: dict, asked):
    """``(annotated, bytes)``: ``out`` annotated once, and the length of the text the reply path sends for it, with
    exact_ints' quoting and the cap note ``_cap_note`` adds when the text is longer than the max_bytes ``asked``. The
    caller sends ``annotated`` itself, because a second read of the deployment notes could add a warning unmeasured."""
    annotated = status_annotate(out)
    sent = exact_ints.exact_reply(annotated)
    text = _dumps(sent)
    note = cap_note_words(asked)
    if note and isinstance(sent, dict) and len(text.encode()) > asked:
        text = _dumps(dict(sent, cap_note=note))
    return annotated, len(text.encode())


def _fit_status(out: dict, asked=None) -> dict:
    """``out`` annotated, and cut to the budget at any load: each cap above bounds a block's rows and not their size,
    so only the reply itself can be measured, as the reply path sends it (``asked`` is the call's max_bytes). ``slim``
    already says that status {full: true} has everything."""
    annotated, n = _as_sent(out, asked)
    if n < STATUS_BUDGET_BYTES:
        return annotated
    for path, keep in _STATUS_SHED:
        holder = out
        for key in path[:-1]:
            holder = holder.get(key) if isinstance(holder, dict) else None
        rows = holder.get(path[-1]) if isinstance(holder, dict) else None
        if keep == "names":
            if isinstance(rows, dict):
                holder[path[-1]] = sorted(rows)
        elif keep is None and rows is not None:
            del holder[path[-1]]
        elif isinstance(rows, list) and len(rows) > keep:
            more = path[-1] + "_more"
            holder[more] = holder.get(more, 0) + len(rows) - keep
            holder[path[-1]] = rows[:keep]
        annotated, n = _as_sent(out, asked)
        if n < STATUS_BUDGET_BYTES:
            return annotated
    # Only a status no real serve writes gets here. It keeps every failure, as counts where the words do not fit.
    q = out.get("gpu_queue") if isinstance(out.get("gpu_queue"), dict) else {}
    health = sorted(out.get("health") or [])
    small = {k: out[k] for k in ("ok", "schema", "busy", "slim") if k in out}
    failed = len(out.get("errors") or []) + out.get("errors_more", 0)
    for names, words in ((True, True), (False, True), (False, False)):
        cut = {**small, **({"errors_more": failed} if failed else {})}
        if health:
            cut.update({"health": health} if names else {"health_more": len(health)})
        if q.get("error"):
            cut["gpu_queue"] = {"error": q["error"] if words else True}
        annotated, n = _as_sent(cut, asked)
        if n < STATUS_BUDGET_BYTES:
            break
    return annotated


_LOCALITY_SLIM_GPU = ("name", "domains", "sms_per_domain", "locality_sreg")
_LOCALITY_SLIM_GPUS = 4


def _slim_locality_gpu(g: dict) -> dict:
    out = {k: g.get(k) for k in _LOCALITY_SLIM_GPU}
    if isinstance(g.get("domain_sms"), list):
        # a server that predates the split counts has none, and then the slim GPU leaves them out
        out["domain_sms"] = [{k: d.get(k) for k in ("domain", "guaranteed", "with_supplemental")}
                             for d in g["domain_sms"] if isinstance(d, dict)]
        out["any_sms"] = g.get("any_sms")
    return out


def _slim_locality(loc: dict) -> Optional[dict]:
    """The KernelBox locality block as the slim status says it, or None while there is none to say
    (still checking, or unavailable: status {full: true} says why): its state and kernel-mode
    driver, and per GPU the domains, the guaranteed SMs per domain, each domain's split counts
    (domain_sms, without the reasons a null count has) and whether the locality registers work."""
    if not isinstance(loc.get("state"), str):
        return None
    out = {"state": loc["state"]}
    if isinstance(loc.get("kernel_driver"), str):
        out["kernel_driver"] = loc["kernel_driver"]
    gpus = loc.get("gpus")
    if isinstance(gpus, list):
        out["gpus"] = [_slim_locality_gpu(g) for g in gpus[:_LOCALITY_SLIM_GPUS]
                       if isinstance(g, dict)]
        if len(gpus) > _LOCALITY_SLIM_GPUS:
            out["gpus_more"] = len(gpus) - _LOCALITY_SLIM_GPUS    # status {full: true} has them
    return out


def _slim_status(st: dict, asked=None) -> dict:
    """The default /mcp status: recent failures and ops lead, then lanes, GPU queue and execution."""
    log = [r for r in (st.get("ops") or []) if isinstance(r, dict)]
    log.reverse()                                   # newest first
    out = {k: st[k] for k in STATUS_SLIM_KEYS[:2] if k in st}
    groups: dict = {}
    for r in log:
        if r.get("ok") is not False:
            continue
        key = (r.get("op"), r.get("stage"), r.get("code"), r.get("error"))
        g = groups.get(key)
        if g is None:
            groups[key] = {k: (_cut_words(r[k], STATUS_ERROR_CHARS) if k == "error" else
                               _cut_words(str(r[k]), STATUS_NAME_CHARS) if k in ("name", "stage", "code") else r[k])
                           for k in ("time", "op", "name", "stage", "code", "error",
                                     "failure_id")    # the whole words: ktime_get {run_id}
                           if r.get(k) not in (None, "")}
        else:
            g["n"] = g.get("n", 1) + 1          # the same failure again, older
    if groups:
        errs = list(groups.values())
        out["errors"] = errs[:STATUS_ERRORS_SHOWN]
        if len(errs) > STATUS_ERRORS_SHOWN:
            out["errors_more"] = len(errs) - STATUS_ERRORS_SHOWN
    health = _failing_blocks(st)
    if health:
        # the static tables are left out, their failures never are
        out["health"] = health
    out["ops"] = [_op_line(r) for r in log[:STATUS_OPS_SHOWN]]
    if len(log) > STATUS_OPS_SHOWN:
        out["ops_more"] = len(log) - STATUS_OPS_SHOWN
    for k in STATUS_SLIM_KEYS[2:]:
        if k in st:
            out[k] = st[k]
    if isinstance(st.get("build"), dict):
        # what is running (the About box's facts), compact: the full block is status {full: true}'s
        from ..build_info import slim_build
        out["build"] = slim_build(st["build"])
    sup = st.get("arch_support")
    if isinstance(sup, dict):
        # which arches an arch-bound tool serves, wanted before a refusal
        out["arch_support"] = {k: v["arches"] for k, v in sup.items()
                               if isinstance(v, dict) and "arches" in v}
    lanes = st.get("lanes")
    if isinstance(lanes, dict):
        slim_lanes = {}
        for k in ("active", "pending"):
            rows = lanes.get(k)
            if isinstance(rows, list) and rows:
                # a busy serve's queue must not crowd out the failures above
                slim_lanes[k] = rows[:STATUS_LANES_SHOWN]
                if len(rows) > STATUS_LANES_SHOWN:
                    slim_lanes[k + "_more"] = len(rows) - STATUS_LANES_SHOWN
        out["lanes"] = slim_lanes
    q = st.get("gpu_queue")
    if isinstance(q, dict):
        rows = q.get("entries")
        error = q.get("error")
        q = {k: q[k] for k in _QUEUE_SLIM if q.get(k) is not None}
        if error:
            q["error"] = _cut_words(str(error), STATUS_ERROR_CHARS)
        if isinstance(rows, list):
            # an agent can act only on its own rows, so they come first wherever they stand in the queue
            mine_first = sorted(rows, key=lambda r: not (isinstance(r, dict) and r.get("mine")))
            q["entries"] = [_queue_row(r) for r in mine_first[:STATUS_QUEUE_SHOWN]]
            if len(rows) > STATUS_QUEUE_SHOWN:
                q["entries_more"] = len(rows) - STATUS_QUEUE_SHOWN
        age = q.get("age_ms")
        if isinstance(age, (int, float)) and not isinstance(age, bool) \
                and age > STATUS_QUEUE_STALE_MS:
            # an old snapshot looks like the queue now unless it says otherwise
            q["stale"] = (f"this snapshot is {age / 1000:.0f} s old (the serve "
                          "last heard from the GPU server then); a refresh is "
                          "under way: status again in a few seconds")
        out["gpu_queue"] = q
    ex = st.get("execution")
    if isinstance(ex, dict):
        slim_ex = {k: _cut_words(ex[k], STATUS_ERROR_CHARS)
                   for k in _EXEC_SLIM if ex.get(k) is not None}
        comp = ex.get("compile")
        if isinstance(comp, dict):
            slim_ex["compile_available"] = comp.get("available")
        out["execution"] = slim_ex
    fl = st.get("sass_fastload")
    if isinstance(fl, dict):
        # Whether the workers' SASS edits loaded from the image's bake (the one way to confirm a
        # deploy runs warm), as counts of KernelBox's words over every engine and worker; status
        # {full: true} has each in KernelBox's shape.
        slim_fl = {"state": fl.get("state")}
        engines = [e for key in ("engines", "inline_engines")
                   for e in (fl.get(key) or {}).values() if isinstance(e, dict)]
        for field in ("tables", "rw_synth"):
            counts: dict = {}
            for e in engines:
                word = str(e.get(field))
                counts[word] = counts.get(word, 0) + 1
            if counts:
                slim_fl[field] = counts
        ident = fl.get("identity")
        if isinstance(ident, dict):
            slim_fl["identity"] = ident.get("baked")
        rows = fl.get("workers")
        if isinstance(rows, list):
            by_state: dict = {}
            for r in rows:
                if isinstance(r, dict):
                    st_ = str(r.get("state"))
                    by_state[st_] = by_state.get(st_, 0) + 1
            if by_state:
                slim_fl["workers"] = by_state
        out["sass_fastload"] = slim_fl
    loc = _slim_locality(st["locality"]) if isinstance(st.get("locality"), dict) else None
    if loc is not None:
        # the GPU's locality domains and whether %locality_domain_id works, wanted before a
        # side-aware kernel is sized (help {topic: "sides"}); status {full: true} has the block,
        # and it is the first thing a status past its budget leaves out
        out["locality"] = loc
    out["slim"] = "status {full: true}: every block and the whole op log"
    return _fit_status(out, asked)


def _tool_status(handler, args: dict) -> Tuple[int, dict]:
    full = args.get("full", False)
    if not isinstance(full, bool):
        return _bad("'full' must be true (every block of GET /api/status) or false")
    # the GPU queue as it is now, when the serve's snapshot is from before the last GPU op ended
    # or is old because nobody looked (a cold agent once read one 973 s old): its read
    # starts first, so it overlaps the fastload wait, and both waits share one bound
    t0, since = time.monotonic(), None
    try:
        since = handler.server.gpu_queue_ask_current(STATUS_QUEUE_STALE_MS / 1000)
    except Exception:
        pass
    # an agent's first look after a deploy gives a never-answered worker a moment
    try:
        handler.server.fastload_status(wait_s=STATUS_FASTLOAD_WAIT_S)
    except Exception:
        pass
    if since is not None:
        try:
            handler.server.gpu_queue_wait_current(
                max(0.0, t0 + STATUS_QUEUE_WAIT_S - time.monotonic()),
                STATUS_QUEUE_STALE_MS / 1000, since=since)
        except Exception:
            pass
    # the caller's own view: a signed admin's includes the own-GPU block (own_gpu.relays), and the
    # shared GPU's queue says "yours" of the caller's own rows only, as the page's status does
    from .gpu_queue_ops import viewer_status
    st = viewer_status(handler)
    out = st if full else _slim_status(st, getattr(handler, "_mcp_asked_max_bytes", None))
    if full:
        from rsi_core.studio_start import fields
        from .deployment_notes import notes
        start = fields((notes() or {}).get("studio_start"))
        if start:
            out = dict(out, studio_start=start)
    asked, about = args.get("boundary"), (st.get("execution") or {}).get("boundary_name")
    if asked and asked != about:
        # status reads the serve's default boundary only, so a GPU it names is not the one asked about
        out["boundary_note"] = (f"execution and gpu_queue describe the serve's default boundary "
                                f"{about or '(unnamed)'}, not {asked!r}: a call with boundary "
                                f"{asked!r} runs on that boundary's GPU, so pass gpu_type with it")
    # (a caller without a request, such as a test's handler, is no connection)
    headers = getattr(handler, "headers", None)
    anon = anonymous_bearer(headers, handler._request_actor()) if headers is not None else None
    if anon:
        out["connection"] = anonymous_connection(anon)
    return 200, out


def _tool_settings(handler, args: dict) -> Tuple[int, dict]:
    change = {k: args[k] for k in ("retention", "sched_default") if k in args}
    if change:
        # the settings an MCP client writes: the same validated, person-only write as the page
        from .handler_api import _settings_update
        return _settings_update(handler, change)
    return 200, handler._settings_payload()


def _tool_page_settings(handler, args: dict) -> Tuple[int, dict]:
    from . import page_settings
    return page_settings.read(args.get("name"), public=bool(getattr(handler.server, "public", False)))


def _tool_cancel(handler, args: dict) -> Tuple[int, dict]:
    return handler.cancel_payload(dict(args))


def _tool_artifact_slice(handler, args: dict) -> Tuple[int, dict]:
    """The GET /api/artifact_slice payload; ``name`` may omit the route's ``.json``."""
    from . import artifact_slice
    name = args.get("name")
    if not isinstance(name, str) or not name:
        return _bad("'name' (the artifact) is required")
    if not name.endswith(".json"):
        name += ".json"
    function = args.get("function")
    if function is not None and not isinstance(function, str):
        return _bad("'function' must be a function name string")
    sections = args.get("sections")
    if isinstance(sections, list) and all(isinstance(x, str) for x in sections):
        sections = ",".join(sections)
    elif sections is not None and not isinstance(sections, str):
        return _bad("'sections' must be a list of section names or a comma-separated string")
    return artifact_slice.slice_payload(handler.server.data_dir, name,
                                        function, sections,
                                        fields=args.get("fields"),
                                        rows=args.get("rows"))


def _tool_patches(handler, args: dict) -> Tuple[int, dict]:
    """GET /api/patches?name=: the same phase gate, then the same view."""
    from . import phased
    name = args.get("name")
    if not isinstance(name, str) or not name:
        return _bad("'name' (the artifact) is required")
    srv = handler.server
    gate = phased.gate_refusal(srv.workdir, "patch_history", {"name": name})
    if gate is not None:
        return gate
    return 200, srv.patches_status(name)


def _tool_get_page(handler, args: dict) -> Tuple[int, dict]:
    return _page_part(handler, args, getattr(handler, "_mcp_max_bytes", None))


def _tool_help(handler, args: dict) -> Tuple[int, dict]:
    from .mcp_help import help_reply
    return help_reply(args, handler)    # the tutorials topic reads this serve's tutorials


# The named tools: adapters over surfaces the HTTP routes already use. No inputSchema means the
# dispatched op's schema (tool_catalog fills it in from serve/op_schemas.py).
_NAMED = {
    "list_kernels": {
        "handler": _tool_list_kernels,
        "description": "Every kernel, and the scratch artifacts.",
        "inputSchema": _obj_schema(
            {"project": {"type": "string", "description": "one project only (scratch: "
                                                         "the scratch artifacts)"},
             "query": {"type": "string",
                       "description": "a substring of any name, symbol or function"},
             "contains": {"type": "string",
                          "description": "3..200 chars: only kernels whose source holds it; each row's matches "
                                         "has the lines (50 kernels, 3 s)"},
             "archived": {"type": "boolean",
                          "description": "only archived (true) or only live (false)"},
             "limit": {"type": "integer", "description": "rows, 1..5000"},
             "offset": {"type": "integer", "description": "the first row"},
             "docs": {"type": "boolean", "default": False,
                      "description": "true: add docs {notes by project, doc by artifact_name}"},
             "sort": {"enum": list(_KERNELS_SORTS), "default": "name",
                      "description": "modified or created: newest first by a row's own last edit or first version"}}),
    },
    "get_version": {
        "handler": _tool_get_version,
        "description": "One version: source, plan, artifact, cubin bytes, or cubin_ref "
                       "(a KernelBox handle to the cubin, no bytes).",
        "inputSchema": _obj_schema(
            {"id": {"type": "string", "description": "a version id (v_…, or a unique prefix of 4+ "
                                               "hex), alias or artifact name"},
             "include": {"type": "array", "items": {"enum": list(_INCLUDE)},
                         "description": "default [\"source\"]; cubin_ref stages the "
                                        "cubin on KernelBox and returns its ref"},
             "boundary": {"type": "string",
                          "description": "with cubin_ref: the KernelBox to stage on (default: the serve's)"}},
            required=["id"]),
    },
    "propose_version": {
        "handler": _tool_propose_version,
        "description": "Build CUDA on the server for gpu_type's arch (no local nvcc): "
                       "SASS mapped to source, registers, spills; or rebuild with edits. "
                       "Fast math is enabled by default.",
        "op": "recompile",
    },
    "run": {
        "handler": _tool_run,
        "description": "Run on the GPU: outputs and verdict; bench: true times; "
                       "compare: true A/Bs vs original or ref (\"ref\": the pin, \"stated\", v_…); "
                       "expected: false skips.",
        "op": "sassrun",
    },
    "help": {
        "handler": _tool_help,
        "description": "Start here: topic \"start\", one page on the loop and the tool for each "
                       "question. Also tool keys, paging, UI panes, inline SASS, plans, fills, "
                       "deployment.",
        "inputSchema": _obj_schema(
            {"topic": {"type": "string",
                       "description": "omit for the topic list and every topic but the guides"},
             "tool": {"type": "string",
                      "description": "with topic keys: every key of this tool"},
             "name": {"type": "string",
                      "description": "with topic tutorials: one tutorial; plan_keys: one section; sass_atlas: one chapter"}}),
    },
    "status": {
        "handler": _tool_status,
        "description": "Serve status: failures, ops, lanes (a queue per kernel), GPU. "
                       "sass_fastload: hit/loaded = baked; built = slower first edit, "
                       "never wrong; not loaded yet = idle.",
        "inputSchema": _obj_schema(
            {"full": {"type": "boolean",
                      "description": "every block of GET /api/status"},
             "boundary": {"type": "string",
                          "description": "status describes the serve's default; another name "
                                         "gets a boundary_note"}}),
    },
    "settings": {
        "handler": _tool_settings,
        "description": "The serve's settings; retention changes version retention, sched_default "
                       "the scheduling preset of builds and edits that name none (a person only).",
        "inputSchema": _obj_schema(
            {"retention": {"type": ["object", "null"],
                           "description": "refused over MCP: a person changes it in Settings"},
             "sched_default": {"type": ["string", "null"],
                               "description": "nvidia_mimicry, conservative, conservative_edits or "
                                              "exact (null: the "
                                              "default)"}}),
    },
    "page_settings": {
        "handler": _tool_page_settings,
        "description": "Read the page settings reported by a kernel's agent folder (up to 30 minutes old), "
                       "with values, options and help. Change them through go {set}.",
        "inputSchema": _obj_schema(
            {"name": {"type": "string", "description": "the kernel, as list_kernels names it"}},
            required=["name"]),
    },
    "cancel": {
        "handler": _tool_cancel,
        "description": "Stop your requests on one kernel (its lane: the kernel's "
                       "request queue), or every request you sent with one cancel_id.",
        "inputSchema": _obj_schema(
            {"name": {"type": "string",
                      "description": "the artifact, or a lane key from status"},
             "cancel_id": {"type": "string",
                           "description": "stop (and refuse later) requests "
                                          "you sent with this id (instead of name)"},
             "grace": {"type": "number",
                       "description": "seconds before the worker is killed"},
             "scope": {"type": "string", "enum": ["mine", "blocking"],
                       "description": "this lane, or every lane blocking it"}}),
    },
    "artifact_slice": {
        "handler": _tool_artifact_slice,
        "description": "A lighter view of a big artifact.",
        "inputSchema": _obj_schema(
            {"name": {"type": "string", "description": "the artifact (k or k.json)"},
             "function": {"type": "string", "description": "only this function"},
             "sections": {"type": ["array", "string"], "items": {"type": "string"},
                          "description": "only these heavy sections (flow, "
                                         "latency, ...)"},
             "fields": {"type": ["array", "string"], "items": {"type": "string"},
                        "description": "only these values: source, "
                                       "flow.blocks, arch, ..."},
             "rows": {"type": ["array", "string"], "items": {"type": "integer"},
                      "description": "[lo, hi): only row-indexed values, cut"}},
            required=["name"]),
    },
    "patches": {
        "handler": _tool_patches,
        "description": "The artifact's SASS patch stack.",
        "inputSchema": _obj_schema(
            {"name": {"type": "string", "description": "the artifact"}},
            required=["name"]),
    },
    "get_page": {
        "handler": _tool_get_page,
        "description": "A part of an over-cap result.",
        "inputSchema": _obj_schema(
            {"handle": {"type": "string", "description": "the result's page.handle"},
             "path": {"type": "string",
                      "description": "a JSON pointer, e.g. /ktime/warps"},
             "offset": {"type": "integer", "description": "the first item"},
             "limit": {"type": "integer", "description": "how many items"},
             "keys": {"type": "boolean", "description": "an object's keys only"}},
            required=["handle"]),
    },
}


_NAMED_FNS = {name: spec["handler"] for name, spec in _NAMED.items()}


def _refusal_words(tool: str, payload):
    """``payload`` with a refusal's empty ``error`` filled from the op's own words.

    Every refusal is ``{ok: false, stage, code, error, hint?}``; one without words gets them from
    ``stderr`` / ``errors`` / ``reason``, else a sentence saying the op gave none. /mcp only: the
    web UI renders a compile failure's ``stderr`` itself.
    """
    if not isinstance(payload, dict) or payload.get("ok") is not False \
            or payload.get("stage") == "done":
        return payload
    err = payload.get("error")
    if not (err is None or (isinstance(err, str) and not err.strip())):
        return payload          # words, or a structured error: kept as it is
    from .failed_runs import error_words
    return dict(payload, error=error_words(tool, payload))


# (caller, kernel) -> the seq of the mover's event a refusal last named to that caller, so each move
# is said once, and a scan that read the events before a newer move never says an older one. In the serve's memory: a restart says each move once more, which is honest.
_TOLD_MAX = 4096
_TOLD_LOCK = forksafe.fresh(threading.Lock())


def _working_changed(handler, name, payload):
    """A refusal of a call on kernel ``name`` with ``working_changed`` when another actor moved
    its working version after the caller's own last build or checkout of it, so an agent
    whose kernel a person rebuilt from the page learns it here, once per move. The history
    records writes only, so a kernel the caller has only read or run gets no note; nor does an
    expect_mismatch, whose ``moved_by`` already says it."""
    me = getattr(handler, "_actor", None)
    if not (isinstance(payload, dict) and payload.get("ok") is False and isinstance(name, str)
            and 0 < len(name) <= _MAX_NAME and _sanitize_name(name) == name
            and "moved_by" not in payload
            and isinstance(me, str) and me and me != "unknown"):
        return payload
    from .checkout_ops import _last_mover
    try:
        moved = _last_mover(handler.server.data_dir, name, since=me)
    except Exception:                           # noqa: BLE001 — advisory: the refusal stands
        return payload
    if not moved:
        return payload
    srv = handler.server
    seq = moved.pop("seq", None)
    with _TOLD_LOCK:
        told = srv.__dict__.setdefault("_working_told", {})
        last = told.get((me, name))
        if isinstance(seq, int) and isinstance(last, int) and seq <= last:
            return payload
        told.pop((me, name), None)
        told[(me, name)] = seq
        if len(told) > _TOLD_MAX:
            told.pop(next(iter(told)))
    return dict(payload, working_changed=dict(moved, note=(
        f"the working version of {name} changed at {moved.get('created_at')} by {moved['actor']} "
        f"({moved.get('op')}) after your last change to it: state {{name: {json.dumps(name)}}} "
        "shows its history")))


# Blocks a reply repeats, as (holder path, key, path of the copy that stays): a first run printed
# its benchmark three times, and a pair whose sides take one signature lists its params twice.
_REPEATED = ((("run",), "execution", ()), (("execution",), "benchmark", ()),
             (("run", "execution"), "benchmark", ()),
             (("eval",), "resolved", ()),
             (("b",), "params", ("a",)))


def _dict_at(obj, path):
    for h in path:
        obj = obj.get(h) if isinstance(obj, dict) else None
    return obj if isinstance(obj, dict) else None


def _replace_at(obj: dict, path, key, value) -> dict:
    """``obj`` with ``obj[path...][key] = value``, copying each dict on the way."""
    out = dict(obj)
    if path:
        out[path[0]] = _replace_at(obj[path[0]], path[1:], key, value)
    else:
        out[key] = value
    return out


# A read-back value is about 8 to 20 bytes of JSON; the cut estimates 16 so it never serializes 8M of them.
_VALUE_BYTES = 16


def _cut_values(out: dict, cap: int, data_dir: Optional[str] = None) -> dict:
    """``out`` with each read-back row the run's .h5 holds whole (readback.HeldValues, which
    readback.held_rows decides) cut, once all rows pass half of ``cap``, to an even share of the
    room the others leave (a head of at least HEAD_ELEMS): a 100% readback of 8M floats once made
    a 165 MB reply. Any other row stays whole, as a run whose .h5 was not written, or a compare's
    original side under a plan [expected], needs, and the reply's paging holds it. Rows are found
    two levels down too (a compare's sides, a pair's, an inline_sass reply's run). ``values_cut``
    says where the rest are, in the words it had before "Saved outputs" unless that cut a row's
    output short, and how long the .h5 lasts under workspace ``data_dir``'s Keep previous H5."""
    from ..abi import HEAD_ELEMS
    from .run.readback import HeldValues
    rows = {}                               # path -> (its rows, the h5_path nearest above them)

    def walk(node, path, h5):
        h5 = node.get("h5_path") if isinstance(node.get("h5_path"), str) else h5
        if isinstance(node.get("outputs"), list):
            rows[path] = (node["outputs"], h5)
        for k, v in node.items():
            if isinstance(v, dict) and len(path) < 2:
                walk(v, path + (k,), h5)
    walk(out, (), None)
    vals = [(isinstance(o["values"], HeldValues), len(o["values"])) for r, _h5 in rows.values()
            for o in r if isinstance(o, dict) and isinstance(o.get("values"), list)]
    room = cap // 2 // _VALUE_BYTES - sum(n for held, n in vals if not held)
    cut = sum(1 for held, _n in vals if held)
    if not cut or sum(n for held, n in vals if held) <= room:
        return out
    from ..h5_keep import keep_count, keep_limit
    from ..launch.roots import h5_keep, h5_lasts
    keep = max(HEAD_ELEMS, room // cut)
    paths = []
    # (its h5_path, output name) -> the most values that .h5 keeps of it, where "Saved outputs" kept
    # fewer than the run read back (HeldValues.saved)
    short = {}
    for path, (r, h5) in rows.items():
        if any(isinstance(o, dict) and isinstance(o.get("values"), HeldValues) for o in r):
            for o in r:
                v = o.get("values") if isinstance(o, dict) else None
                if isinstance(v, HeldValues) and v.saved is not None and v.saved < int(o.get("read_back") or len(v)):
                    short.setdefault((h5, str(o.get("name") or f"param {o.get('param')}")), int(v.saved))
            out = _replace_at(out, path, "outputs", [
                dict(o, values=o["values"][:keep])
                if isinstance(o, dict) and isinstance(o.get("values"), HeldValues) else o for o in r])
            paths.append(h5)
    files = list(dict.fromkeys(filter(None, paths)))
    rest = f"the rest are in h5_path {', '.join(files)}"
    if short and len(files) > 1:
        # a pair's two files may keep different counts of one output, so name
        # the file each count is in
        rest += (", except that Saved outputs (saved_outputs) or the plan's saved key kept only "
                 + " and ".join(f"the first {n:,} values of {name}" + (f" in {h5}" if h5 else "")
                                for (h5, name), n in short.items()))
    elif short:
        # the file holds less than "the rest": say what it holds
        rest += (", except that Saved outputs (saved_outputs) or the plan's saved key kept only "
                 + " and ".join(f"the first {n:,} values of {name}" for (_h5, name), n in short.items())
                 + " there, so a value past that count is in no file")
    previous = keep_count(data_dir)
    lasts = h5_lasts(previous, "That .h5") + (
        "; " if previous is None else " unless a saved plan names this run's id, so read what you need now; ")
    out["values_cut"] = (f"each buffer the .h5 holds shows its first {keep} values (read_back counts what "
                         f"the run read); {rest}: "
                         "h5_meta lists its datasets (out_<name> for an output, <name> for an input, "
                         "ref_<name> for what it was compared against), h5_slice reads them and "
                         "h5_stats sums them up. " + lasts + h5_keep(keep_limit(data_dir)))
    return out


def _once(out: dict, key: str) -> dict:
    """``out`` with each later copy of a ``key`` string, in its first three levels, a
    ``{"$same_as"}`` pointer to the first: a pair's ~700-character l2_note rode six times."""
    seen, later = {}, []

    def walk(node, path):
        for k, v in node.items():
            if k == key and isinstance(v, str):
                if v in seen:
                    later.append((path, seen[v]))
                else:
                    seen[v] = "/" + "/".join(path + (k,))
            elif isinstance(v, dict) and len(path) < 3:
                walk(v, path + (k,))
    walk(out, ())
    for path, first in later:
        out = _replace_at(out, path, key, {"$same_as": first})
    return out


def slim_reply(payload, *, full_timings: bool = False, max_bytes: int = DEFAULT_MAX_BYTES,
               data_dir: Optional[str] = None):
    """What an MCP reply carries of ``payload``: a repeated block once (elsewhere a
    ``{"$same_as": "/<pointer>"}`` to the copy that stays), an inline-SASS refusal's words once
    (inline_sass_errors.for_agent), the stage timings as their total unless asked, no run's .h5
    read, and read-back values only up to half of ``max_bytes`` (_cut_values, under the serve's
    ``data_dir``)."""
    from ..stages import SCHEMA as STAGE_TIMINGS_SCHEMA
    if not isinstance(payload, dict):
        return payload
    out = _cut_values(dict(payload), max_bytes, data_dir)
    # a run's own .h5 read is the web page's, which paints the run from it (run/execute.py
    # _own_file_read); an agent asks h5_meta when it wants it, so its replies stay the size they were
    out.pop(H5_READ_KEY, None)
    for side in ("run", "a", "b"):
        if isinstance(out.get(side), dict) and H5_READ_KEY in out[side]:
            out[side] = {k: v for k, v in out[side].items() if k != H5_READ_KEY}
    t = out.get(TIMINGS_KEY)
    if not full_timings and isinstance(t, dict) and t.get("schema") == STAGE_TIMINGS_SCHEMA:
        out[TIMINGS_KEY] = {**({"total_ms": t["total_ms"]} if "total_ms" in t else {}),
                            "full": f"send {TIMINGS_KEY}: true for the spans"}
    for holder, key, kept in _REPEATED:
        top, node = (_dict_at(out, kept) or {}).get(key), _dict_at(out, holder)
        if top is not None and node is not None and node.get(key) == top:
            out = _replace_at(out, holder, key, {"$same_as": "/" + "/".join(kept + (key,))})
    from .inline_sass_errors import for_agent
    out = for_agent(out)
    vr = out.get("version_row")
    if isinstance(vr, dict) and out.get("version_id") \
            and (vr.get("desc") or {}).get("id") == out["version_id"]:
        # a build's catalog row is the web UI's crumb; get_version reads it
        out["version_row"] = {"$same_as": "/version_id", "full": "get_version {id}"}
    return out


def _rpc_error(rid, code: int, message: str, data=None) -> dict:
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": rid, "error": error}


_TSV_TABLES = ("tsv", "tsv_preview", "summary_tsv")


def _tool_content(name, payload, text):
    """Expose each table as raw TSV, after the reply's other fields as JSON (its provenance, warnings, notes,
    file paths and paging), because a client may read only the text content."""
    if name == "sass_pipe" and isinstance(payload, dict) and payload.get("ok"):
        tables = [payload[k] for k in _TSV_TABLES if isinstance(payload.get(k), str)]
        if tables:
            # a table paging replaced with its {"$page": ...} pointer stays in the JSON part
            rest = {k: v for k, v in payload.items() if not (k in _TSV_TABLES and isinstance(v, str))}
            return [{"type": "text", "text": part} for part in (_dumps(rest), *tables)]
    return [{"type": "text", "text": text}]


def _rpc_result(rid, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _take_max_bytes(args: dict):
    """``(cap, None)`` from the popped ``max_bytes``, or ``(None, refusal)``.

    Absent or null: DEFAULT_MAX_BYTES; 0: the hard cap; else clamped to [MIN_MAX_BYTES, hard cap]
    (an over-cap reply's page.cap says which applied).
    """
    from .validate import refuse
    v = args.pop(MAX_BYTES_KEY, None)
    if v is None:
        return DEFAULT_MAX_BYTES, None
    if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
        if v == 0:
            return _MAX_TEXT, None
        return min(max(v, MIN_MAX_BYTES), _MAX_TEXT), None
    got = repr(v)
    got = got if len(got) <= 80 else got[:80] + "…"
    return None, refuse(400, "request", "bad_max_bytes",
                        f"'max_bytes' must be an integer >= 0: 0 is the reply whole "
                        f"(up to {_MAX_TEXT}), a smaller cap than {MIN_MAX_BYTES} is "
                        f"raised to it; got {got}",
                        hint=f"leave it out for the default, {DEFAULT_MAX_BYTES}")


def _take_detail(name: str, args: dict, whole: bool = False):
    """``(level, None)`` from the popped ``detail`` of a tool that cuts its reply by it, else ``(None, None)``.

    Every tool takes ``detail``, as the server's instructions say, and a tool whose reply has one form
    answers it whole at every level (an agent sent it to plan and met unknown_key). A level that is not
    one of DETAIL_LEVELS refuses on every tool. propose_version's ``brief`` is the old spelling (true =
    "brief", false = "full"); both sent and disagreeing refuses. ``whole`` (``max_bytes: 0``) defaults the
    level to "full".
    """
    from . import mcp_brief
    from .validate import refuse
    level = args.pop(mcp_brief.DETAIL_KEY, None)
    levels = ", ".join(f'"{x}"' for x in mcp_brief.DETAIL_LEVELS)
    if name not in mcp_brief.detail_tools():
        if level is not None and level not in mcp_brief.DETAIL_LEVELS:
            return None, refuse(400, "request", "bad_detail",
                                f"'detail' must be one of {levels}; {name}'s reply has one form, "
                                "which every level sends whole")
        return None, None
    old = args.pop("brief", None) if name == "propose_version" else None
    if old is not None and not isinstance(old, bool):
        return None, refuse(400, "request", "bad_detail",
                            f"'brief' must be true (detail \"brief\") or false "
                            f"(detail \"full\"); detail takes {levels}")
    if level is not None and level not in mcp_brief.DETAIL_LEVELS:
        default_level = "brief" if name == "bench_pair" else mcp_brief.DETAIL_DEFAULT
        return None, refuse(400, "request", "bad_detail",
                            f"'detail' must be one of {levels} "
                            f"(default \"{default_level}\")")
    said = None if old is None else ("brief" if old else "full")
    if level is not None and said is not None and level != said:
        return None, refuse(400, "request", "bad_detail",
                            f"detail {level!r} and brief {old!r} disagree: send "
                            "detail alone (brief is its old spelling)")
    default_level = "brief" if name == "bench_pair" else mcp_brief.DETAIL_DEFAULT
    return level or said or ("full" if whole else default_level), None


#: the key of a tools/call result's ``_meta`` that holds the HTTP status of the reply
STATUS_META = "kernelscope/status"

def tool_op(name: str) -> str:
    """The op an MCP tool runs (propose_version: recompile, run: sassrun), else the tool's own name."""
    return _NAMED.get(name, {}).get("op", name)


def call_known(name: str) -> bool:
    from . import _OPS
    return name in _NAMED_FNS or (name in _OPS and name not in RETIRED)


def _logged_call(name, code: int, payload) -> dict:
    """A tools/call as the call log records it (serve/calllog.py): a known tool by name with the op
    it runs; any other name is "unknown", since it is the caller's own text."""
    if not (isinstance(name, str) and call_known(name)):
        return {"op": "unknown", "code": code, "payload": payload}
    # a copy of the tool's answer, which the shaping that follows cannot change
    return {"op": tool_op(name), "tool": name, "code": code,
            "payload": dict(payload) if isinstance(payload, dict) else payload}


def _stamps(handler, header: str) -> list:
    """Every copy of the personal front's ``header`` on this request, which the front sets and never passes on from a
    client (people._FRONT_HEADERS)."""
    headers = getattr(handler, "headers", None)
    return (headers.get_all(header) if headers is not None else None) or []


def charged_refusal(handler, name: str):
    """The refusal of a call to the tool ``name`` that the personal front charged as another tool, or as a message that
    calls none (people.NO_TOOL), or stamped more than once (people.CHARGED_TOOL_HEADER), else None. The front charged
    it, without parsing its large body, by the method and tool its first 8 KiB name, and a key past them may name a
    dearer one, which this serve's parse would take."""
    from .people import CHARGED_TOOL_HEADER, NO_TOOL
    charged = _stamps(handler, CHARGED_TOOL_HEADER)
    if not charged or charged == [name]:
        return None
    from .validate import refuse
    what = "a message that calls no tool, as its first 8 KiB name another method" if charged == [NO_TOOL] else \
        f"the tool {', '.join(charged)[:80]!r}, the one its first 8 KiB name"
    return refuse(400, "request", "charged_tool_differs",
                  f"this call was charged as {what}, and it calls {name[:80]!r}, so it ran nothing",
                  hint="name the method and the tool once, before any large arguments")


def charged_arguments_refusal(handler, op: str, arguments):
    """The refusal of a request for the op or MCP tool ``op`` whose ``arguments``, as this serve parsed them, set another
    value of a key than the personal front charged it by, or that it stamped more than once or not as JSON
    (people.CHARGED_ARGUMENTS_HEADER), else None. The front read those keys from the first 8 KiB of a large body that
    it did not parse, and a key past them may set another value, which this serve's parse takes. A run key those bytes
    did not settle is no refusal: stamped RUN_UNSETTLED, a run the parse finds none of is said in the answer's
    people.RUN_UNUSED_HEADER (handler.end_headers), so the front gives back the GPU run it charged; stamped RUN_DROPPED,
    an early run the parse finds is dropped from ``arguments``, which the request then runs with, as the front drops
    one from a body it parsed when the hour has no GPU run left."""
    from .people import CHARGED_ARGUMENTS_HEADER
    from .person_budget import RUN_DROPPED, RUN_UNSETTLED, charged_value
    stamps = _stamps(handler, CHARGED_ARGUMENTS_HEADER)
    if not stamps:
        return None
    try:
        charged = json.loads(stamps[0]) if len(stamps) == 1 else None
    except ValueError:
        charged = None
    arguments = arguments if isinstance(arguments, dict) else {}
    if not isinstance(charged, dict):
        differs = ["its stamp"]
    else:
        differs = []
        for key, value in sorted(charged.items()):
            runs = charged_value(op, key, arguments.get(key))
            if value == RUN_UNSETTLED and key != "name":
                if runs is False:
                    handler.run_unused = key
            elif value == RUN_DROPPED and key != "name":
                if runs is True:
                    arguments.pop(key)
            elif runs != value:
                differs.append(key)
    if not differs:
        return None
    from .validate import refuse
    return refuse(400, "request", "charged_arguments_differ",
                  f"this request was charged by what its first 8 KiB set of {', '.join(differs)[:80]}, and the whole "
                  "body sets another value, so it ran nothing",
                  hint="set name, run and early_run once each, before any large argument")


def _call_tool(handler, name: str, args: dict) -> Tuple[int, dict]:
    """Resolve one tool call: a named adapter, else the op table via the shared dispatch core. Nothing runs for a call
    the personal front charged as another tool or by other arguments (charged_refusal, charged_arguments_refusal)."""
    from . import _OPS
    from . import gpu_ops as _gpu_ops
    refusal = charged_refusal(handler, name) or charged_arguments_refusal(handler, name, args)
    if refusal is not None:
        return refusal
    if name in RETIRED:
        return None                    # unknown: the protocol-level error names the replacement
    # a cpu-only server refuses GPU work here too, since the named adapters skip the dispatch
    refusal = _gpu_ops.cpu_only_refusal(name, args)
    if refusal is not None:
        return refusal
    if name in _NAMED_FNS:
        def call(a):
            a, refusal = _named_args(handler, name, a)
            return refusal if refusal is not None else _NAMED_FNS[name](handler, a)
    elif name in _OPS:
        def call(a):
            code, payload = _dispatch(handler, name, with_mcp_defaults(name, a))
            if name == "kernel_new":
                # a new kernel for a B200 or B300 names the guide to read before optimizing it, as a build does
                from .mcp_versions import _with_arch_guide, unpatched_kernel_new
                payload = _with_arch_guide(unpatched_kernel_new(payload))
            return code, payload
    else:
        return None                    # unknown: protocol-level error
    if name in build_first.TOOLS:
        # a measurement of a build that is not up to date builds it first, as propose_version would
        return build_first.measure(handler, tool_op(name), args, call)
    return call(args)


def handle_post(handler) -> None:
    """Keep paging publications bound to the workspace state that admitted this request. Binding them
    reads the item store's retirement state before anything of the request runs, and a store that cannot
    be read then answers the request with a refusal that names it, rather than closing the connection
    with no reply (a serve out of file descriptors dropped every MCP request)."""
    from ..items import ItemError
    from .mcp_pages import call_scope
    with contextlib.ExitStack() as scope:
        try:
            scope.enter_context(call_scope(handler.server))
        except ItemError as exc:
            _store_unavailable(handler, exc)
            return
        _handle_post(handler)


# The item store's refusals whose words a caller may read, when they come as a plain ItemError:
# items/database.py words those in fixed text, to which store_unavailable and store_busy add SQLite's
# message (_shown_cause). The words of a subclass's refusal, such as LayoutError's, which names the
# data directory, and of any other refusal go only to the serve's log.
_STORE_REFUSALS_SHOWN = frozenset({"store_unavailable", "store_missing", "store_schema", "store_runtime",
                                   "store_busy"})
# SQLite's own words for its error codes, which name nothing of the store. Another message of SQLite's,
# such as "no such table: <name>" or "malformed database schema (<name>)", can hold any name, so a
# caller reads SQLite's code name in its place.
_SQLITE_PLAIN = frozenset({
    "unable to open database file", "database is locked", "database table is locked", "disk I/O error",
    "database disk image is malformed", "file is not a database", "attempt to write a readonly database",
    "database or disk is full", "out of memory", "locking protocol"})


def _shown_cause(exc) -> str:
    """The words of the store's refusal ``exc`` that a caller may read: for a plain ItemError with a code
    in _STORE_REFUSALS_SHOWN its own, where SQLite's message, unless it is one of _SQLITE_PLAIN, becomes
    SQLite's code name (SQLITE_ERROR, for one); for any other refusal, only that the serve's log gives
    the cause."""
    import sqlite3
    from ..items import ItemError
    if type(exc) is not ItemError or exc.code not in _STORE_REFUSALS_SHOWN:
        return "the serve's log gives the cause."
    text, sqlite_error = str(exc), exc.__cause__
    if not isinstance(sqlite_error, sqlite3.Error):
        return text
    said = str(sqlite_error)
    if not said or said in _SQLITE_PLAIN:
        return text
    return text.replace(said, getattr(sqlite_error, "sqlite_errorname", None) or type(sqlite_error).__name__)


def _store_unavailable(handler, exc) -> None:
    """Answer an MCP request whose item store could not be read before anything of it ran. The body is
    read first, so the answer carries the request's id and the connection stays in step. A tool call
    is refused the way every tool refusal is, in its result, whose _meta status is 503, so a client
    raises it as it does an HTTP 503 (lineinfo_split.client); another request gets a JSON-RPC error with
    the refusal as its data; a notification, or a body that cannot be read, gets 503 with the error."""
    import logging
    error = f"This serve could not read its item store, so the request ran nothing: {_shown_cause(exc)}"
    refusal = {"ok": False, "stage": "store", "code": "store_unavailable", "cause": exc.code, "error": error,
               "hint": "nothing of the request ran, so it may be sent again; if this repeats, the serve's "
                       "operator reads the serve's log, which names the cause and counts the serve's open "
                       "file descriptors, and restarts the serve"}
    logging.getLogger(__name__).error("MCP request refused, the item store could not be read (%s: %s); %s",
                                      exc.code, exc, _descriptors_open())
    msg, err = handler._read_json_body()
    rid = msg.get("id") if err is None else None
    params = msg.get("params") if err is None else None
    if rid is None:
        handler._send_json(503, _rpc_error(None, -32603, refusal["error"], data=refusal))
        return
    if msg.get("method") == "initialize":
        info = params.get("clientInfo") if isinstance(params, dict) else None
        # the call log names the client by its clientInfo, as a served initialize's record does
        handler._call = {"op": "initialize", "client": info.get("name") if isinstance(info, dict) else None,
                         "code": 503, "payload": refusal}
    if msg.get("method") == "tools/call":
        name = params.get("name") if isinstance(params, dict) else None
        handler._call = _logged_call(name, 503, refusal)
        handler._send_json(200, _rpc_result(rid, {"content": [{"type": "text", "text": _dumps(refusal)}],
                                                  "structuredContent": refusal, "isError": True,
                                                  "_meta": {STATUS_META: 503}}))
        return
    handler._send_json(200, _rpc_error(rid, -32603, refusal["error"], data=refusal))


def _descriptors_open() -> str:
    """How many file descriptors this process holds against its soft limit, for the log line of a store
    that could not be read: running out of them is one way that happens. Listing them takes one more, so a
    process with none left says so instead."""
    import os
    import resource
    soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    limit = "no soft limit" if soft == resource.RLIM_INFINITY else f"a soft limit of {soft}"
    try:
        held = len(os.listdir("/proc/self/fd")) - 1          # less the listing's own
    except OSError as exc:
        return f"its open file descriptors could not be counted ({exc}), against {limit}"
    return f"it holds {held} open file descriptors against {limit}"


def _handle_post(handler) -> None:
    """POST /mcp: one JSON-RPC message in, one JSON reply out.

    The body comes through the handler's own ``_read_json_body``, the reader every /api route uses,
    so transport hardening cannot diverge between the two bindings; a JSON-RPC batch lands on its
    object-shape refusal.
    """
    srv = handler.server
    msg, err = handler._read_json_body()
    if err is not None:
        code, payload = err
        kind = -32700 if "invalid JSON" in str(payload.get("error")) else -32600
        handler._send_json(code, _rpc_error(None, kind, str(payload.get("error"))))
        return
    if msg.get("jsonrpc") != "2.0":
        handler._send_json(400, _rpc_error(None, -32600, "not a JSON-RPC 2.0 message"))
        return
    rid = msg.get("id")
    method = msg.get("method")
    # method + id is a request, method alone a notification (202), no method malformed
    if not isinstance(method, str) or not method:
        handler._send_json(400, _rpc_error(
            rid, -32600, "a JSON-RPC message needs a string 'method'"))
        return
    if rid is None:
        handler.send_response(202)
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return
    params = msg.get("params")
    # the call log's record until the answer: a malformed call is a refused one
    if method == "tools/call":
        handler._call = _logged_call(params.get("name") if isinstance(params, dict) else None,
                                     400, {"ok": False, "code": "bad_request"})
    elif method == "initialize":
        handler._call = {"op": "initialize", "code": 400,
                         "payload": {"ok": False, "code": "bad_request"}}
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        handler._send_json(400, _rpc_error(rid, -32602, "'params' must be an object when present"))
        return
    profile, listed, perr = _profile_of(handler)
    if perr is not None and method in ("initialize", "tools/list"):
        handler._send_json(200, _rpc_error(rid, -32602, perr))
        return
    if method == "initialize":
        from .. import __version__
        instructions = initialize_instructions(
            profile, listed, anonymous_bearer(handler.headers, handler._request_actor()))
        asked = params.get("protocolVersion")
        version = asked if asked in _PROTOCOL_VERSIONS else _PROTOCOL_VERSIONS[0]
        info = params.get("clientInfo")
        # the call log's record (serve/calllog.py): the one place a client names itself
        handler._call = {"op": "initialize",
                         "client": info.get("name") if isinstance(info, dict) else None}
        handler._send_json(200, _rpc_result(rid, {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "kernelscope",
                           "title": "KernelScope serve",
                           "version": __version__},
            "instructions": instructions,
        }))
        return
    if method == "ping":
        handler._send_json(200, _rpc_result(rid, {}))
        return
    if method == "tools/list":
        tools = listed_tools(tool_catalog())
        if listed is not None:
            tools = [t for t in tools if t["name"] in listed]
        handler._send_json(200, _rpc_result(rid, {"tools": [advertised(t) for t in tools]}))
        return
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments")
        if args is None:
            args = {}
        elif not isinstance(args, dict):
            # never dispatch a tool with an empty body for a malformed shape
            handler._send_json(200, _rpc_error(
                rid, -32602, "'arguments' must be an object when present"))
            return
        if not isinstance(name, str) or not name:
            handler._send_json(200, _rpc_error(rid, -32602, "tools/call needs params.name"))
            return
        args = dict(args)
        asked = args.get(MAX_BYTES_KEY)
        cap, cap_refusal = _take_max_bytes(args)
        full_timings = args.pop(TIMINGS_KEY, None)
        if full_timings is not None and not isinstance(full_timings, bool) and cap_refusal is None:
            from .validate import refuse
            cap_refusal = refuse(400, "request", "bad_timings",
                                 f"'{TIMINGS_KEY}' must be true (the stage "
                                 "timings whole) or false (their total only)")
        detail, detail_refusal = _take_detail(
            name, args, whole=asked == 0 and not isinstance(asked, bool))
        if cap_refusal is None:
            cap_refusal = detail_refusal
        handler._mcp_max_bytes = cap
        handler._mcp_asked_max_bytes = asked     # the slim status measures the cap note it may get
        plan_save = is_plan_save(name, args)     # before the tool reads args
        kernel = args.get("name")
        from . import drain as _drain
        counter = srv.__dict__.get("_dispatching")
        try:
            if cap_refusal is not None and call_known(name):
                got = cap_refusal
            else:
                # its every dispatch and the gaps between them count, from before the drain's check, so
                # a drain that begins meanwhile sees the call or refuses it
                person = _drain.is_person(getattr(handler, "_actor", None))
                with counter.held(person) if counter is not None else contextlib.nullcontext():
                    # only a real serve drains: it counts its calls (test stubs and bare handlers do not)
                    if counter is not None and _drain.refuses_now(srv.workdir, tool_op(name), args, person):
                        got = 503, _drain.refusal()     # a release's drain (serve/drain.py): nothing starts
                    else:
                        got = _call_tool(handler, name, args)
        except Exception as e:                 # tool errors ride the result
            got = 500, {"ok": False, "stage": "internal", "error": f"{type(e).__name__}: {e}"}
            srv.log_op({"op": "mcp:" + name, "name": "", "ok": False, "stage": "internal"})
        if got is None:
            handler._call = _logged_call(name, 404, {"ok": False, "code": "unknown_tool"})
            handler._send_json(200, _rpc_error(rid, -32602, f"unknown tool {name!r}: " + (
                f"it was retired from MCP, so {RETIRED[name]}" if name in RETIRED
                else "tools/list on /mcp?profile=all lists every tool")))
            return
        code, payload = got
        handler._call = _logged_call(name, code, payload)   # the tool's answer, not its envelope
        payload = _working_changed(handler, kernel, _refusal_words(name, payload))
        from .deployment_notes import annotate
        # the slim status comes annotated, as it was measured; a status refusal or error does not
        if not (name == "status" and 200 <= code < 300 and isinstance(payload, dict) and "slim" in payload):
            payload = annotate(name, payload)
        payload = slim_reply(payload, full_timings=full_timings is True,
                             max_bytes=cap or DEFAULT_MAX_BYTES, data_dir=getattr(srv, "data_dir", None))
        if detail is not None:
            from . import mcp_brief
            payload = mcp_brief.at_detail(
                name, payload, detail, _nbytes, hold=_holder(handler, name),
                asked=(TIMINGS_KEY,) if full_timings is True else ())
        # judged on the answer itself: an outline may leave `ok` out
        refused = isinstance(payload, dict) and payload.get("ok") is False
        saved = plan_save_outline(handler, payload, asked) if plan_save else None
        if saved is not None:
            payload = exact_ints.exact_reply(saved)
            text, unheld = _dumps(payload), False
        else:
            payload, text, unheld = shape_reply(handler, name, payload, cap or DEFAULT_MAX_BYTES)
            # on the reply as shaped, brief first, so every other copy points at one it kept
            once = _once(payload, "l2_note") if isinstance(payload, dict) else payload
            if once is not payload:
                payload, text = once, _dumps(once)
            payload, text = _cap_note(payload, text, asked, cap)
        handler._send_json(200, _rpc_result(rid, {
            "content": _tool_content(name, payload, text),
            "structuredContent": payload,
            # A refusal envelope is an error even when HTTP sends it with 200. An over-cap success
            # is not while its page is held; one that could not be held is partial: an error.
            "isError": not (200 <= code < 300) or refused or unheld,
            # the status /api/<op> answers this reply with, so a client tells a refusal (4xx, 5xx) from a
            # run that failed on the GPU (200, ok false) as an HTTP caller does (lineinfo_split.client)
            "_meta": {STATUS_META: code},
        }))
        return
    handler._send_json(200, _rpc_error(rid, -32601, f"unknown method {method!r}"))


def handle_other(handler) -> None:
    """GET/DELETE /mcp: 405, since this server offers no SSE stream and keeps no session state."""
    handler.send_response(405)
    body = json.dumps(_rpc_error(None, -32600,
                                 "POST one JSON-RPC message to /mcp; "
                                 "this server offers no SSE stream and "
                                 "keeps no session state")).encode()
    handler.send_header("Allow", "POST")
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
