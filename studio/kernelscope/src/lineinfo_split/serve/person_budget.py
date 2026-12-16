"""Each person's hourly budget of builds and shared-GPU runs at the personal front.

Fair turns hold a looping person to a share of the box, but they hold it for ever, so a paired agent or a script with
a person's cookie could keep the shared machine busy around the clock. So the front counts, for each person over a
rolling hour, the builds (builds) and the runs on the shared GPU (gpu_runs) that it lets through to that person's
serve, whatever their outcome, since a loop of failing builds costs the box the same. Past the budget it refuses the
request with 429 and when the next one frees (OverBudget), before the request can start their serve or wait in
admission (people.py:PersonalFront._proxy). A request that both builds and runs counts in each. The owner, admins and
the owner console are served by the root itself and never proxied, so they are never counted.

The charges below are for a public personal install, the one the host runs, whose people's serves answer the page
alone (KSCOPE_PUBLIC crosses into each). On a personal install that is not page-only, a
sweep and a climb try can start more dispatches than they are charged, because a public serve's caps on them
(sweep_ops.py:public_cap_refusal, page_surface.public_refusal) do not hold there, and so can a default NCU profile
that NCU stopped at its limit, which such a serve profiles again as its hardware part (profile_ops._hardware_instead)
and a public one never does.

One unit of the GPU budget is one GPU dispatch: one KernelBox call that runs work on the shared GPU. It is not a
kernel launch, because KernelBox bounds what one dispatch may hold the GPU for and how many a person may have in line.
On a public serve nearly every GPU op starts one dispatch, its compare sides, timing rounds and sweep points being
items of that one, so a request is charged one (gpu_runs), with these exceptions:
- ktime with capture_mode "probe" starts two (ktime/probe.py), so it is charged two, and its probe compiles
  (ktime_probe_op.py:capture), so it is a build too;
- a build that arms an early run (recompile with early_run, early_run.py) is charged its GPU run as it arms it, and
  once it goes to its serve leaves its person a credit that the page's collect of that run (sassrun with
  early_run_token) spends instead of a GPU run (HourlyBudget.take, publish). A collect with no credit left is
  charged one, because the serve runs it afresh when nothing was filed (run/prepare.py), so no token, bogus or
  reused, buys a run that no build paid for. When the hour has no GPU run left, the build goes on without its early
  run (people.py strips early_run from the body);
- a trace without `kernel` (or `function`) compiles and traces every kernel of its source, one dispatch each
  (run/trace.py), and the front cannot count them without reading the person's source, so it is charged the whole
  rest of the hour's builds and GPU runs (REST_OF_HOUR). The page names the kernel whenever its kernel picker has
  one (webui/livearmed.js:traceBody), so only a trace of a source with nothing built yet goes without;
- a form that dispatches nothing is charged nothing: a preview (sassrun's dry_run true or "submit", project_run's
  dry_run true, ktime's and sass_trace's plan_only, ktime's check), the two cancels, CompileIQ's reads and its
  prepare, and get_version's cubin_ref, which only stages the cubin (cubin_ref.py).
What the front cannot see is not charged: any dispatch may run up to three times on the wrong-chip retry
(smside_ops.ATTEMPTS) and once more when KernelBox evicted its staged cubin (mcp_exec._dispatch_with_restage, and a
profile's profile_ops._dispatch).

A request is never charged less than it costs: one that needs more of a kind than a whole hour allows is refused
with 400, since it could never go.

A body over 256 KiB is never parsed at the front (people.py: PARSE_MAX_BYTES), so its request is charged the most its
op can cost with any arguments (unread_charge), never less than its parse would be, but for what its first 8 KiB set
for certain, read as clients send them. An MCP call names its tool only in its body, so a large one is charged as the
costliest call of the tool its first 8 KiB name (called_tool), which its serve then holds it to, or else of the
costliest tool, a trace that names no kernel: the rest of the hour. One whose first 8 KiB name another method than
tools/call calls no tool, so it is charged nothing, and its serve runs no tool for it (called_method). The key that
makes a build, an inline SASS patch or a SASS edit run on the GPU (HEAD_KEY: early_run or run) is read from those
bytes too (head_arguments), as the page sends it there, null when it asks for no run (webui/kssession.js
chargedFirst), and so is the kernel a request names, by whose last compile a large build waits for a slow turn or not
(people.py). Its serve then refuses the request if its own parse finds another value of either, so a scan that a
client fools costs a refusal, never a free GPU run (people.CHARGED_ARGUMENTS_HEADER). One whose run key those bytes do
not settle, as an agent may send it, is charged its GPU run, which is given back once its serve's parse finds it asks
for none, as main charged its parse none (RUN_UNSETTLED). When the hour has no GPU run left, a large build goes on
without its early run as a parsed one does, its serve dropping the early run it finds (RUN_DROPPED), and another op
whose run is not settled goes on charged none, its serve refusing a run it finds. One more
exception keeps a person's typing free: the page sends a SASS draft to sass_textedit for a dry run after each pause in
typing (webui/sasseditchecks.js), and such a request dispatches nothing without the key run, so one of up to 1 MiB
whose bytes cannot hold that key is charged nothing (cannot_run). The front receives that op's large body before it
charges the request, to look at it (SCANNED_OP), the first 8 KiB of an MCP call and of a request whose op builds or
has a HEAD_KEY, and every other large body only after every check.

The counts are times, kept by person key (people.guest_id, the name of their home, as `.presses.json` keys people),
never a name or a label. In memory they are monotonic times, so a step of the wall clock neither frees nor holds a
count; only the front's own file BUDGET_FILE in the people directory, which no person's serve may write, holds wall
clock times, so a restart of the front does not hand everyone a fresh hour. The file holds at most the budget's number
of times for each person and kind, only people with a count in the last hour, and never more than the reader takes
(FILE_MAX_BYTES). The counts outlive a reset of the person's data, which would otherwise refill both budgets at the
price of a password; they go when the person deletes their account (studio/cloud/docs/PERSON_DATA.md).
"""
from __future__ import annotations

import bisect
import collections
import contextlib
import json
import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass

from . import admission

# The budget's defaults, sized for a person working by hand: a build a minute and two GPU runs a minute, for an hour.
# The serve's environment sets each (limits_from_env), and 0 switches that budget off.
BUILDS_PER_HOUR = 60
GPU_RUNS_PER_HOUR = 120
WORDS = {"build": ("build", "builds"), "gpu_run": ("GPU run", "GPU runs")}
HOUR_S = 3600.0
CODE = "person_hour_budget"
# The ops whose request may compile, for the budget: admission.BUILD_OPS, which admission chose for memory, and five
# it leaves out (_COMPILES), each charged one build a call. Reset and checkout rebuild only a base that cannot be put
# back from its frozen build, which reserves nothing worth a build's room but still runs nvcc on the box
# (reset_ops.py:_reset_project calls _op_project_build, checkout_ops.py:_build_base calls _op_recompile_locked); the
# front cannot tell which one rebuilds, so each counts. compile_advisor runs nvcc on every call (compile_advisor.py),
# and the page sends it only when its person presses the compile time analysis button (webui/app_source.js:runCtAdv),
# as often as they press it, so each call counts. guest_build compiles one file in a worker of the serve it reaches
# (guest_build.py): a visitor's reaches the guest serve, under the door's per-network limits and never this budget,
# but a person may post one to their own serve (page_surface.py lets the page send it), so each call counts.
# import_binary checks the cubin it imports with ptxas and nvdisasm (import_ops.py:_precheck), so each import counts,
# but a chunk of a chunked upload only stores bytes and counts nothing (_chunk_only).
# ktime counts too when its probe compiles (builds).
_COMPILES = frozenset({"reset", "checkout", "compile_advisor", "guest_build", "import_binary"})
BUILD_OPS = admission.BUILD_OPS | _COMPILES
# The charge of a request that may start any number of builds and GPU runs (a trace without `kernel`): all that is
# left of the hour, or one when nothing is, so it is refused (HourlyBudget.take).
REST_OF_HOUR = "rest of the hour"
# The front's file of the counts, beside its tally, and how often it is written when the counts changed: a crash
# loses at most that many seconds of counts, and no request waits on the disk. The file is read as at most
# FILE_MAX_BYTES, so it is written as at most that too (HourlyBudget.save).
BUDGET_FILE = ".person-budget.json"
SCHEMA = "kscope-person-budget@1"
SAVE_EVERY_S = 10.0
FILE_MAX_BYTES = 4 << 20


def limits_from_env(environ=None) -> dict:
    """{kind: the most of it one person may have let through in an hour, 0 for no limit}, from the serve's
    environment: KSCOPE_PERSON_BUILDS_PER_HOUR and KSCOPE_PERSON_GPU_RUNS_PER_HOUR."""
    environ = os.environ if environ is None else environ
    return {"build": _per_hour("KSCOPE_PERSON_BUILDS_PER_HOUR", environ.get("KSCOPE_PERSON_BUILDS_PER_HOUR"),
                               BUILDS_PER_HOUR),
            "gpu_run": _per_hour("KSCOPE_PERSON_GPU_RUNS_PER_HOUR", environ.get("KSCOPE_PERSON_GPU_RUNS_PER_HOUR"),
                                 GPU_RUNS_PER_HOUR)}


def _per_hour(name, raw, default) -> int:
    """The setting ``name``'s value ``raw``: unset or empty keeps ``default``, and anything but a whole number in
    ASCII digits raises ValueError naming the variable, so a typo refuses the serve at its start (as
    server.public_switch does) rather than run with a budget nobody chose. The install's supervisor passes a value on
    only when it is such a number (studio/cloud/selfhost/kernelgod.py:whole_number), so a typo there never stops the
    front."""
    value = (raw or "").strip()
    if not value:
        return default
    try:
        if value.isascii() and value.isdigit():
            return int(value)
    except ValueError:
        pass                    # past the interpreter's digit limit for int()
    raise ValueError(f"{name}={raw!r} is invalid: use a whole number of requests per person per hour, "
                     f"or 0 for no limit (unset is {default})")


def charge(op, arguments, headers) -> dict:
    """What a POST for the op or MCP tool ``op`` with these JSON ``arguments`` and these request ``headers`` is
    charged, as HourlyBudget.take's keywords: its builds, its GPU runs, and whether it arms or collects a build's
    early run (the module's note)."""
    runs = gpu_runs(op, arguments, headers)
    op = _op_name(op)
    arguments = arguments if isinstance(arguments, dict) else {}
    return {"builds": builds(op, arguments), "gpu_runs": runs,
            "arms": bool(runs) and op in ("recompile", "recompile_upgrade"),
            "collects": bool(runs) and op == "sassrun" and arguments.get("early_run_token") is not None}


def _op_name(op):
    """The op an MCP tool runs (gpu_ops.MCP_NAMED_OPS), or ``op`` itself."""
    from .gpu_ops import MCP_NAMED_OPS
    return MCP_NAMED_OPS.get(op, op) if isinstance(op, str) else op


def _traces_every_kernel(op, arguments) -> bool:
    """Whether a request is a trace that names no kernel, which traces each of its source's (run/trace.py:op_trace)."""
    return op == "trace" and not (arguments.get("kernel") or arguments.get("function"))


def builds(op, arguments):
    """How many builds a POST for the op or MCP tool ``op`` with these JSON ``arguments`` is charged: 1 when it may
    compile (BUILD_OPS), REST_OF_HOUR for a trace that names no kernel, or 0."""
    op = _op_name(op)
    arguments = arguments if isinstance(arguments, dict) else {}
    if op in _COMPILES:
        return 0 if arguments.get("dry_run") is True or _chunk_only(op, arguments) else 1
    if op == "ktime":
        return 1 if gpu_runs(op, arguments, {}) == 2 else 0       # a probe's run compiles its probe
    if not admission.builds(op, arguments):
        return 0
    return REST_OF_HOUR if _traces_every_kernel(op, arguments) else 1


def _chunk_only(op, arguments) -> bool:
    """Whether an import_binary request only stores a chunk of a chunked upload (import_ops.py:_source): it names
    the upload and does not commit it. The commit runs the import, and a request in any other form imports or is
    refused, so each of those counts. A chunk over 256 KiB is not parsed at the front, so it is charged a build as
    the costliest import (unread_charge). Only a personal install that is not page-only takes chunks at all, since a
    public serve's page sends its one inline bundle (page_surface.page_imports), and its owner is never charged."""
    return op == "import_binary" and "upload" in arguments and arguments.get("commit") is not True


def gpu_runs(op, arguments, headers):
    """How many GPU runs a POST for the op or MCP tool ``op`` with these JSON ``arguments`` is charged: the GPU
    dispatches it may start on the shared GPU, REST_OF_HOUR when the front cannot count them, or 0 when it starts none.
    A request stamped for the person's own Modal GPU (own_gpu.JOB_HEADER) starts none, because their serve streams its
    GPU calls to their page or refuses it, a malformed stamp included (handler.py:_gpu_stamped)."""
    from .gpu_ops import gpu_use
    from .own_gpu import JOB_HEADER
    op = _op_name(op)
    if not isinstance(op, str) or headers.get(JOB_HEADER) is not None or gpu_use(op, arguments) is None:
        return 0
    arguments = arguments if isinstance(arguments, dict) else {}
    if op in NO_DISPATCH or _previews(op, arguments):
        return 0
    if _traces_every_kernel(op, arguments):
        return REST_OF_HOUR
    return 2 if op == "ktime" and arguments.get("capture_mode") == "probe" else 1


# GPU work by gpu_ops that starts no dispatch of its own (the module's note)
NO_DISPATCH = frozenset({"gpu_queue_cancel", "compileiq_cancel", "compileiq_capabilities", "compileiq_list",
                         "compileiq_prepare", "compileiq_result", "compileiq_servers", "compileiq_status",
                         "get_version", "put_artifact"})


def _previews(op, arguments) -> bool:
    """Whether a request is a preview that dispatches nothing, by the rule its own handler applies: the worker's
    (op_worker._launches_nothing: sassrun's dry_run true, ktime's check, ktime's and sass_trace's plan_only), and two
    it leaves out, sassrun's dry_run "submit" (run/execute.py:_run_launch) and project_run's dry_run true, which the
    page sends for its previews (webui/project.js) and which compiles and runs nothing (project2.py)."""
    from .op_worker import _launches_nothing
    if op == "sassrun" and arguments.get("dry_run") == "submit":
        return True
    if op == "project_run":
        return arguments.get("dry_run") is True
    return _launches_nothing(op, arguments)


# The arguments that make each op cost the most, for a request whose body the front did not read (unread_charge): for
# the ops that some arguments make dearer, those (_COSTLIER_ARGUMENTS), and none for every other op an MCP tool runs
# (_PLAIN_COST_OPS), since its arguments can only make it a preview that builds or runs nothing, or a collect that
# spends an early run's credit, and a trace with none is charged the rest of the hour. Every MCP tool's op has its
# entry, so each new tool's costliest arguments are decided as it is added (tests/test_personal_unread_body.py checks).
# A run, compare or sweep, and a SASS patch's or edit's run, may name ref "stated" and build that reference
# (admission.builds), but an unread body is charged no build for it: the front gives back only a GPU run its serve's
# parse finds unused, so every large run or patch would pay a build it almost never makes. That one build goes
# uncharged instead.
_COSTLIER_ARGUMENTS = {"ktime": {"capture_mode": "probe"}, "recompile": {"early_run": {}},
                       "recompile_upgrade": {"early_run": {}}, "inline_sass": {"run": {}}, "sass_textedit": {"run": {}},
                       "climb": {"action": "init"}, "ref_set": {"_stated": True}, "sweep_plan_edit": {"save": True}}
_PLAIN_COST_OPS = frozenset("""
    agent_workspace artifact_slice bench_ledger bench_pair bookmark cancel checkout checkout_repair compare
    comparison_get compile_advisor compileiq_apply compileiq_cancel compileiq_list compileiq_prepare
    compileiq_result compileiq_servers compileiq_start compileiq_status compileiq_validate correlate crossval
    crossval_asm crossval_rw defines_list diff exp_tree get_page get_version gpu_queue_cancel h5_accuracy
    h5_case_compare h5_diff h5_list h5_meta h5_slice h5_stats help import_binary import_ir import_launch
    inline_sass_optimize inline_sass_ref inline_sass_words isa_skim kbox_reschedule kernel_delete kernel_meta
    kernel_new kernel_text_search
    ktime_diff ktime_get
    ktime_marks ktime_query ktime_report latency_recompute launch_preview launch_spec library_source library_symbol
    list_kernels load_export numscope_diff page_settings patch_history patches plan plan_convert plan_eval
    plan_generate plan_header plan_trust power_get profile profile_diff profile_get profile_source project_build
    project_build_upgrade project_delete project_entries project_load project_meta project_run project_save
    project_trace put_artifact readback_preview rebuild ref_compare ref_config reset retention run_result
    run_status runs
    sass_atlas sass_banks sass_capture sass_check sass_deps sass_diagnose sass_diff sass_lint sass_pane sass_pipe
    sass_pipes sass_provenance sass_range
    sass_sb_queues sass_trace sass_trace_get sassrun settings
    share_create source_preprocessed split_refine stage_ledger state status store_export store_import sweep
    sweep_get sweep_list trace trace_diff trace_explain trace_get trace_list tutorial_offer undo_list
    workspace_free workspace_rules workspace_usage workspaces""".split())
COSTLIEST_ARGUMENTS = {**{op: {} for op in _PLAIN_COST_OPS}, **_COSTLIER_ARGUMENTS}
# The MCP tool whose call can cost the most: a trace that names no kernel, charged the rest of the hour's builds and
# GPU runs (tests/test_personal_unread_body.py checks that no other tool's call can cost more).
COSTLIEST_TOOL = "trace"
# The key of each op's arguments that makes it run on the GPU (gpu_ops.gpu_use), which an unread request's charge reads
# from its first bytes (head_arguments) in place of the costliest: a build's early run, and a SASS patch's or edit's
# run.
HEAD_KEY = {"recompile": "early_run", "recompile_upgrade": "early_run", "inline_sass": "run", "sass_textedit": "run"}
# The stamps of a HEAD_KEY that those bytes do not settle (people.CHARGED_ARGUMENTS_HEADER), as no charged_value is: its
# GPU run charged, and given back when the serve's parse finds it asks for none (people.RUN_UNUSED_HEADER); or no GPU
# run charged, as the hour had none left, so the serve drops a build's early run that its parse finds, as the front
# drops a parsed one (HourlyBudget.take's strip). Another op charged no run that way is stamped false, as one whose
# first bytes say it asks for none, and its serve refuses a run it finds.
RUN_UNSETTLED = "unsettled"
RUN_DROPPED = "dropped"
# The bytes the key "run" must be spelled with in a JSON body that has no \u escape: the serve reads a body as
# strict UTF-8 (handler.py:_read_json_body), and a key may be followed by JSON's whitespace before its colon.
_RUN_KEY = re.compile(rb'"run"[ \t\n\r]*:')
# The largest body cannot_run looks at: a SASS draft of about 25,800 instructions at 40.6 bytes each, four times the
# 6,300 of a long one typed by hand, so its two scans take about 3 ms at most (11 to 24 ms at 8 MiB, measured on the host).
RUN_CHECK_MAX_BYTES = 1 << 20
# The one op whose body over 256 KiB the front receives before it charges the request, to scan it (cannot_run)
SCANNED_OP = "sass_textedit"


def unread_charge(op, headers, body=None, read=None) -> dict:
    """What a POST for the op or MCP tool ``op`` is charged when the front does not parse its body (people.py:
    PARSE_MAX_BYTES), as charge() says of unread_arguments'."""
    return charge(op, unread_arguments(op, body, read)[0], headers)


def unread_arguments(op, body=None, read=None) -> tuple:
    """The arguments a POST for the op or MCP tool ``op`` whose body the front does not parse is charged by, and what
    its serve must find in its body for that charge -> (those arguments, {key: its charged_value}, which the front
    stamps on the request, people.CHARGED_ARGUMENTS_HEADER): the costliest any request for ``op`` can send, but for
    the op's HEAD_KEY as its first bytes set it for certain (``read``, head_arguments' answer), or for a SCANNED_OP
    whose ``body``, received before its charge, cannot hold the key run (cannot_run), none. A HEAD_KEY that its first
    bytes do not settle is stamped RUN_UNSETTLED, so its serve says whether its parse finds a run."""
    op = _op_name(op)
    arguments, key = dict(COSTLIEST_ARGUMENTS.get(op, {})), HEAD_KEY.get(op)
    if key is not None and read is not None and (key in read[0] or read[1]):
        arguments[key] = read[0].get(key)                                   # as read, or set nowhere in the body
        return arguments, {key: charged_value(op, key, arguments[key])}
    if op == SCANNED_OP and body is not None and cannot_run(body):
        return {}, {}
    return arguments, {} if key is None else {key: RUN_UNSETTLED}


def run_key(op):
    """The HEAD_KEY of the op or MCP tool ``op``, or None."""
    return HEAD_KEY.get(_op_name(op))


def charged_value(op, key, value):
    """What the charge of a request for the op or MCP tool ``op`` reads of its argument ``key``'s ``value``, the same
    at the front and at its serve (mcp_binding.charged_arguments_refusal): whether a HEAD_KEY makes it use the GPU
    (gpu_ops.gpu_use), and a kernel's name as it is."""
    from .gpu_ops import gpu_use
    return value if key == "name" else gpu_use(op, {key: value}) is not None


# How an MCP message over 256 KiB may name its method (called_method), and a tools/call its tool, for its charge
# (called_tool), within its first TOOL_HEAD_BYTES: a JSON object whose members before "params" are only "jsonrpc", "id"
# and "method", each once, "method" and "jsonrpc" plain strings and "id" any JSON string or number, and then, for a
# tools/call, "params", an object with one "name" member, a plain tool name, among members skipped whole (_skip_value),
# such as the "_meta" that the Python MCP SDK sends first, and no "params" after it. No key the scan reads may hold an
# escape, which could spell "name" or "params", and no value it skips may nest deeper than TOOL_HEAD_DEPTH. It reads on
# to the object's end, to the TOOL_HEAD_BYTES edge, or through TOOL_HEAD_STEPS values and members, whichever comes
# first: anything that is not JSON before then, a second name or params, or no name, and the call is charged as the
# costliest tool's. What comes after is the serve's to read, and the serve runs no tool but the one the front charged
# (people.CHARGED_TOOL_HEADER). The arguments of a call it names a tool for, and a page op's own object, are read the
# same way for name and HEAD_KEY's keys (head_arguments).
# TOOL_HEAD_STEPS bounds a scan's time: 8 KiB of short values took called_tool 2.5 to 4.5 ms to read, and
# call_id as long again; within 256 steps, 0.4 ms at most and 0.8 ms for both (members {"a":0,...} the dearest, measured
# on the host at a load of 17 to 25). A call from the SDK names its tool within its first few.
TOOL_HEAD_BYTES = 8 << 10
TOOL_HEAD_DEPTH = 64
TOOL_HEAD_STEPS = 256
_SPACE = re.compile(rb'[ \t\r\n]*')
_PLAIN_STRING = re.compile(rb'"[\x20\x21\x23-\x5b\x5d-\x7e]*"')
_TOOL_NAME = re.compile(rb'"([A-Za-z0-9_]{1,64})"')
# A JSON string as the serve's parse takes it (json.loads, strict): no raw control character, only JSON's escapes. The
# closing quote is its own group, so a string the head cuts off is told from one that is not JSON.
_STRING = re.compile(rb'"(?:[^"\\\x00-\x1f]++|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})*+(")?')
_CUT_ESCAPE = re.compile(rb'(?:\\(?:u[0-9a-fA-F]{0,3})?)?')
_NUMBER = rb'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
_SCALAR = re.compile(rb'true|false|null|' + _NUMBER)
_ID_NUMBER = re.compile(_NUMBER)
_CUT_SCALAR = re.compile(rb't(?:r(?:ue?)?)?|f(?:a(?:l(?:se?)?)?)?|n(?:u(?:ll?)?)?'
                         rb'|-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?)?')
CUT = -1        # what a reader of the head returns when the head ends inside what it reads


def _string_end(head, at):
    """The end of the JSON string at ``at``, CUT when the head ends inside it, or None when there is none there."""
    if at == len(head):
        return CUT
    string = _STRING.match(head, at)
    if string is None:
        return None
    if string.group(1):
        return string.end()
    return CUT if _CUT_ESCAPE.fullmatch(head, string.end()) else None


def _scalar_end(head, at):
    """The end of the number, true, false or null at ``at``, CUT when the head ends inside it (or right after it, as a
    number may go on), or None when there is none there."""
    scalar = _SCALAR.match(head, at)
    if scalar is not None and scalar.end() < len(head):
        return scalar.end()
    return CUT if _CUT_SCALAR.fullmatch(head, at) else None


def _member(head, at):
    """The object member key at ``at``, after whitespace -> (the key's bytes, quotes and all, where its value begins),
    or (None, CUT) when the head ends inside the key or before its colon, or (None, None) when there is none."""
    at = _SPACE.match(head, at).end()
    end = _string_end(head, at)
    if end is None or end == CUT:
        return None, end
    colon = _SPACE.match(head, end).end()
    if colon == len(head):
        return None, CUT
    return (head[at:end], colon + 1) if head[colon:colon + 1] == b":" else (None, None)


def _skip_value(head, at, steps):
    """The end of the whole JSON value at ``at`` in ``head``, CUT when the head ends inside it, or None when it is not
    JSON or nests deeper than TOOL_HEAD_DEPTH. A loop over a stack of the objects and arrays open around it, so no
    depth costs a recursion, and each byte is read a bounded number of times. ``steps``: a one-item list of the values
    the scan may still read (TOOL_HEAD_STEPS), which ends it as the head's edge does (CUT) when it runs out."""
    closers = []
    while True:
        steps[0] -= 1
        if steps[0] < 0:
            return CUT
        at = _SPACE.match(head, at).end()
        first = head[at:at + 1]
        if first in (b"{", b"["):
            closers.append(b"}" if first == b"{" else b"]")
            if len(closers) > TOOL_HEAD_DEPTH:
                return None
            at = _SPACE.match(head, at + 1).end()
            if head[at:at + 1] == closers[-1]:
                closers.pop()
                at += 1
            else:
                if first == b"{":
                    _key, at = _member(head, at)
                    if at is None or at == CUT:
                        return at
                continue                                # the first value inside it
        else:
            at = _string_end(head, at) if first == b'"' else _scalar_end(head, at)
            if at is None or at == CUT:
                return at
        while True:                                     # after a whole value, close what it ends
            if not closers:
                return at
            at = _SPACE.match(head, at).end()
            follows = head[at:at + 1]
            if follows != closers[-1]:
                break
            closers.pop()
            at += 1
        if not follows:
            return CUT
        if follows != b",":
            return None
        if closers[-1] == b"}":
            _key, at = _member(head, at + 1)
            if at is None or at == CUT:
                return at
        else:
            at += 1


def _call_members(head, escapes=False):
    """The members an MCP message ``head`` opens with before its "params", as TOOL_HEAD_BYTES' note says -> ({b"id": its
    raw value, b"method": ..., ...}, where the value of params begins), or None when it opens otherwise, holds any
    other key, a key twice, or a value that is not whole, or names no method. The one reader of these members, for
    called_method, called_tool and call_id. With ``escapes``, "jsonrpc" and "method" may be any JSON string, as call_id
    reads them, since an id read so costs nothing (_tools_call decodes the method then); called_method's and
    called_tool's charge take only their plain spelling, and charge any other as the costliest tool's."""
    at = _SPACE.match(head).end()
    if not head.startswith(b"{", at):
        return None                                     # a batch, a byte order mark, another encoding
    at, members = at + 1, {}
    while True:
        key, at = _member(head, at)
        if key == b'"params"':
            break
        if key not in (b'"jsonrpc"', b'"id"', b'"method"') or key[1:-1] in members:
            return None                                 # any other key, an escaped one, or one twice
        at = _SPACE.match(head, at).end()
        if key != b'"id"' and not escapes:
            plain = _PLAIN_STRING.match(head, at)
            end = None if plain is None else plain.end()
        elif head.startswith(b'"', at):
            end = _string_end(head, at)
        elif key == b'"id"':
            number = _ID_NUMBER.match(head, at)
            end = None if number is None else number.end()
        else:
            end = None                                  # a jsonrpc or method that is no string
        if end is None or end == CUT:
            return None
        members[key[1:-1]] = head[at:end]
        at = _SPACE.match(head, end).end()
        if not head.startswith(b",", at):
            return None
        at += 1
    return (members, at) if b"method" in members else None


def _tools_call(head, escapes=False):
    """_call_members' answer for a tools/call ``head``, else None. With ``escapes`` (call_id), a method spelled with
    escapes is decoded as the serve's parse decodes it."""
    opened = _call_members(head, escapes)
    if opened is None or opened[0][b"method"] == b'"tools/call"':
        return opened
    try:
        method = json.loads(opened[0][b"method"]) if escapes else None
    except ValueError:
        return None                                     # a string that is not UTF-8
    return opened if method == "tools/call" else None


def _members_after_params(head, at, steps):
    """The members a tools/call ``head`` holds after its params, whose value ends at ``at`` -> ({b"id": its raw value,
    ...}, how the head ends: "closed" by the call's closing brace, CUT inside a member or once ``steps`` run out
    (_skip_value), or None when it is not JSON, or holds an escaped key or params again). The one reader of these
    members, for called_tool and call_id."""
    members = {}
    while True:
        steps[0] -= 1
        if steps[0] < 0:
            return members, CUT
        at = _SPACE.match(head, at).end()
        if not head.startswith(b",", at):
            return members, "closed" if head.startswith(b"}", at) else CUT if at == len(head) else None
        key, at = _member(head, at + 1)
        if key is None or b"\\" in key or key == b'"params"':
            return members, CUT if key is None and at == CUT else None
        start = _SPACE.match(head, at).end()
        at = _skip_value(head, start, steps)
        if at is None or at == CUT:
            return members, at
        members[key[1:-1]] = head[start:at]


def allowed_id(rpc_id):
    """``rpc_id`` when JSON-RPC allows it as a call's id, a string or a finite number, else None: no id, true, an
    object, or 1e999, which a parse makes infinity."""
    if isinstance(rpc_id, bool) or not isinstance(rpc_id, (str, int, float)):
        return None
    return rpc_id if not isinstance(rpc_id, float) or math.isfinite(rpc_id) else None


def call_id(body, past_params=True):
    """The id of an unparsed tools/call ``body``, any JSON string or number, read from its first TOOL_HEAD_BYTES as
    called_tool reads them, whatever tool it names, else None: so the front answers an agent's call that it refuses
    unread by the call's id (people.send_bodies_busy). The SDKs send the id after params, so it is read there when
    params ends within the head, and else only from before params, as a large call's id is past the head. With no
    ``past_params`` only the members before params are read, which walks none of params: called_tool_and_id reads a
    head's id so when its walk could read no members of the head (_params gives none), as at an escaped method,
    and reads it with ``past_params`` when that walk ends without the id."""
    head = bytes(body[:TOOL_HEAD_BYTES])
    opened = _tools_call(head, escapes=True)
    if opened is None:
        return None
    members, at = opened
    steps = [TOOL_HEAD_STEPS]
    at = _skip_value(head, at, steps) if past_params else None
    if at is not None and at != CUT:
        members = {**members, **_members_after_params(head, at, steps)[0]}  # a later id is the one a parse keeps
    return _members_id(members)


def _members_id(members):
    """The id among a call's raw ``members``, as JSON-RPC allows it (allowed_id), else None."""
    try:
        rpc_id = json.loads(members[b"id"]) if b"id" in members else None
    except ValueError:
        return None                                     # a string that is not UTF-8
    return allowed_id(rpc_id)


def called_method(body):
    """The method an unparsed MCP message ``body`` names in its first TOOL_HEAD_BYTES, before its params, as
    TOOL_HEAD_BYTES' note says, else None. One that names another method than tools/call calls no tool, so the front
    charges it nothing, and its serve runs no tool for it, however its params go on (people.NO_TOOL)."""
    opened = _call_members(bytes(body[:TOOL_HEAD_BYTES]))
    return None if opened is None else opened[0][b"method"][1:-1].decode()


def called_tool(body):
    """The MCP tool an unparsed tools/call ``body`` names in its first TOOL_HEAD_BYTES, as TOOL_HEAD_BYTES' note says,
    else None: the call is then charged as the costliest tool's. A key past the edge may still name another tool,
    which the serve's parse would take, so the front stamps this one on the call and the serve refuses any other
    (people.CHARGED_TOOL_HEADER). A name that is no tool of the serve's, a retired one or a misspelling, is as certain:
    its call is charged as main charged the op it names (the most a retired build can cost, and nothing for a name no
    op has), and its serve runs nothing for it (mcp_binding.call_known)."""
    return _params(bytes(body[:TOOL_HEAD_BYTES]))[0]


def called_tool_and_id(body):
    """(called_tool's answer, the call's id) for an unparsed tools/call ``body``, from a walk of its head: the id
    among the members before params, and after it when params ends within the head, as the SDKs send it; and when the
    walk takes the head for no call with plain members, such as a method spelled with escapes, as call_id reads it
    from before params alone, which walks nothing. The front's one read of a call over people.PARSE_MAX_BYTES, for
    its charge and for any refusal's answer. When that walk finds no id, because it
    stopped in params, at an escaped key, a second name or an empty params, or ran out of its TOOL_HEAD_STEPS there,
    the id gets a read of its own (call_id), which skips params whole with steps all its own,
    so a head with no id within it costs one more bounded walk."""
    head = bytes(body[:TOOL_HEAD_BYTES])
    name, _arguments, members = _params(head)
    if members is None:
        return name, call_id(head, past_params=False)
    rpc_id = _members_id(members)
    return name, rpc_id if rpc_id is not None else call_id(head)


def _params(head):
    """The tool a tools/call ``head`` names in its params, as TOOL_HEAD_BYTES' note says, and where its arguments begin
    -> (the tool's name, or None when the head names none for certain; where the value of params' "arguments" begins,
    or None when params holds none, or two, whose last one a parse keeps; the call's members read on the way, those
    before params and those after it when params ends within the head, or None when the head opens as no tools/call
    with plain members). The one reader of params, for called_tool, called_tool_and_id and head_arguments."""
    opened = _tools_call(head)
    if opened is None:
        return None, None, None
    members, at = opened
    at = _SPACE.match(head, at).end()
    if not head.startswith(b"{", at):
        return None, None, members
    name, arguments, twice, at, steps = None, None, False, at + 1, [TOOL_HEAD_STEPS]
    while True:                                         # the members of params
        steps[0] -= 1
        if steps[0] < 0:
            ended = CUT                                 # as at the head's edge
            break
        key, at = _member(head, at)
        if key is None:
            ended = CUT if at == CUT else None          # no key: cut off, or not JSON (an empty params among it)
            break
        if b"\\" in key:
            return None, None, members                  # an escaped key, which may spell "name"
        if key == b'"name"':
            tool = _TOOL_NAME.match(head, _SPACE.match(head, at).end())
            if name is not None or tool is None:
                return None, None, members              # a second name, or one that is no plain tool name
            name, at = tool.group(1).decode(), tool.end()
        else:
            start = _SPACE.match(head, at).end()
            if key == b'"arguments"':
                twice, arguments = twice or arguments is not None, start
            at = _skip_value(head, start, steps)
            if at is None or at == CUT:
                ended = at
                break
        at = _SPACE.match(head, at).end()
        follows = head[at:at + 1]
        if follows != b",":
            ended = "closed" if follows == b"}" else CUT if not follows else None
            break
        at += 1
    if ended == "closed":
        after, ended = _members_after_params(head, at + 1, steps)  # past params' closing brace
        members = {**members, **after}                              # a later id is the one a parse keeps
    if ended is None or name is None or (ended == CUT and len(head) < TOOL_HEAD_BYTES):
        return None, None, members                      # not JSON, no name, or a whole body that ends too soon
    return name, None if twice else arguments, members


# The keys head_arguments reads: a build's kernel name, and each HEAD_KEY
_READ_KEYS = frozenset({b'"name"', b'"run"', b'"early_run"'})


def head_arguments(body, mcp=False):
    """What an unparsed request ``body`` sets in its first TOOL_HEAD_BYTES of name, run and early_run, each value read
    whole, as called_tool reads a tool: in its JSON object, or in the arguments of an MCP tools/call (``mcp``) whose
    tool they name -> ({key: its value}, whether that object ends within them, so a key it does not set there is set
    nowhere), or None when they cannot be read for certain: no such object, a call that names no tool or its
    arguments twice, an escaped key, which may spell any key, a key of these twice, whose last one a parse keeps, or
    anything that is not JSON. A key that the head ends inside, or does not reach, is not in it, and is charged as the
    costliest (unread_arguments)."""
    head = bytes(body[:TOOL_HEAD_BYTES])
    at = _params(head)[1] if mcp else _SPACE.match(head).end()
    if at is None or not head.startswith(b"{", at):
        return None
    found, at, steps = {}, at + 1, [TOOL_HEAD_STEPS]
    if head.startswith(b"}", _SPACE.match(head, at).end()):
        return found, True
    while True:                                         # the members of the object
        steps[0] -= 1
        if steps[0] < 0:
            return found, False                         # as at the head's edge
        key, at = _member(head, at)
        if key is None:
            return (found, False) if at == CUT else None
        if b"\\" in key:
            return None
        start = _SPACE.match(head, at).end()
        at = _skip_value(head, start, steps)
        if at is None:
            return None
        if at == CUT:
            return found, False                         # the head ends inside this value
        if key in _READ_KEYS:
            if key[1:-1].decode() in found:
                return None
            try:
                found[key[1:-1].decode()] = json.loads(head[start:at])
            except ValueError:
                return None                             # a string that is not UTF-8
        at = _SPACE.match(head, at).end()
        follows = head[at:at + 1]
        if follows == b"}":
            return found, True
        if follows != b",":
            return (found, False) if not follows else None
        at += 1


def cannot_run(body) -> bool:
    """Whether a JSON ``body`` of at most RUN_CHECK_MAX_BYTES cannot hold the key run, at any depth: it has no \\u
    escape, which could spell the key any way, and no "run" followed by a colon. sass_textedit dispatches on the GPU
    only with that key (gpu_ops.gpu_use), so the page's dry run of a long SASS draft, sent after each pause in typing,
    stays free unparsed. A larger body is taken to hold it."""
    return len(body) <= RUN_CHECK_MAX_BYTES and b"\\u" not in body and _RUN_KEY.search(body) is None


@dataclass
class OverBudget:
    """A request refused because its person has fewer than ``asked`` of this hour's ``limit`` of ``kind`` left
    (``left``); enough frees in ``frees_in_s``, or never (None) when it asks more than the whole hour allows.
    ``own_gpu``: the person could run this op on their own Modal GPU instead."""
    kind: str
    limit: int
    frees_in_s: float | None
    asked: int = 1
    left: int = 0
    own_gpu: bool = False

    @property
    def retry_after_s(self) -> int | None:
        return None if self.frees_in_s is None else max(1, math.ceil(self.frees_in_s))

    def sentence(self) -> str:
        one, many = WORDS[self.kind]
        some = one if self.asked == 1 else many
        if self.frees_in_s is None:
            words = (f"This request needs {self.asked} {some} on this shared machine, and the hour allows "
                     f"{self.limit}.")
        else:
            minutes = math.ceil(self.frees_in_s / 60)
            when = "in under a minute" if self.frees_in_s < 60 else f"in {minutes} minute{'' if minutes == 1 else 's'}"
            if self.left:
                words = (f"This would start {self.asked} {some} on this shared machine, and {self.left} of this hour's "
                         f"{self.limit} {'is' if self.left == 1 else 'are'} left. Enough will be free {when}.")
            elif self.asked == 1:
                words = (f"You have used this hour's {self.limit} {one if self.limit == 1 else many} on this shared "
                         f"machine. The next one frees {when}.")
            else:
                words = (f"You have used this hour's {self.limit} {many} on this shared machine. The {self.asked} "
                         f"this request needs will be free {when}.")
        return words + (" Your own Modal GPU has no such limit." if self.own_gpu else "")

    def payload(self) -> dict:
        """The refusal's JSON, in the shape of the front's other refusals (people.send_refused)."""
        return {"ok": False, "stage": "request", "code": CODE, "error": self.sentence(),
                "retry_after_s": self.retry_after_s,
                "detail": {"kind": self.kind, "limit": self.limit, "asked": self.asked, "left": self.left,
                           "frees_in_s": self.retry_after_s}}


@dataclass(eq=False)
class Ticket:
    """What one request was counted as: ``person``'s ``counts`` by kind at monotonic time ``at``. ``reached`` once it
    went to the person's serve, or keeps its counts though it never did (people.py: a body that never came); one
    that did not gives its counts back (HourlyBudget.give_back). ``armed``: it armed an early run, and leaves a credit
    for its collect once it goes to its serve (``published``, HourlyBudget.publish); ``spent``: the time of the credit
    its collect spent; ``strip``: it armed one, or asked for a run its first bytes did not settle (``unsettled``), that
    the hour had no GPU run left for, so it must go on without it."""
    person: str
    counts: dict
    at: float
    reached: bool = False
    armed: bool = False
    published: bool = False
    spent: float | None = None
    strip: bool = False


def _expire(stamps, now):
    """Drop from the left of ``stamps``, oldest first, every time an hour old or more at ``now``."""
    while stamps and stamps[0] <= now - HOUR_S:
        stamps.popleft()


def _is_time(value) -> bool:
    """Whether ``value`` from the file is a finite number. Comparisons only, never math.isfinite, which raises on a
    huge integer; NaN fails the first and the infinities the second."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value \
        and -1e18 < value < 1e18


class HourlyBudget:
    """The times each person's counted builds and GPU runs were let through, by person key and kind, over the last
    hour. ``limits`` is limits_from_env's; ``path`` the front's file, read here and written by save(), or None to keep
    the counts in memory only; ``clock`` the monotonic clock the counts are kept on, and ``wall`` the wall clock the
    file holds them on."""

    def __init__(self, limits, path=None, clock=time.monotonic, wall=time.time):
        self.limits, self.path, self.clock, self.wall = dict(limits), path, clock, wall
        self._mu = threading.Lock()             # the counts, which every counted request takes for a moment
        self._write_mu = threading.Lock()       # one write of the file at a time, so an older one never lands last
        self._saved_at = float("-inf")          # when save() last looked (monotonic, real)
        self._written = None                    # the document the file holds, as far as this front knows
        self._said_full = False                 # the file was last cut to FILE_MAX_BYTES, and the log said so
        self._stamps = self._load()
        # {person: monotonic times of the early runs their builds armed and paid for, oldest first}: in memory only,
        # each spent by one collect or gone an hour after its arm, so never more than the hour's builds (or, with no
        # build limit, its GPU runs) that paid for them
        self._credits = {}

    def take(self, person, *, builds=0, gpu_runs=0, arms=False, collects=False, unsettled=False):
        """Count a request of ``person``'s charged ``builds`` and ``gpu_runs`` (each a count or REST_OF_HOUR, as
        charge() says) -> (Ticket, None), or (None, OverBudget) when a kind it counts in has too little left, and then
        nothing is counted. ``arms``: a build that arms an early run, whose GPU run leaves a credit, or, when no GPU
        run is left, is dropped and the build goes on without it (Ticket.strip). ``unsettled``: a large request charged
        a GPU run that its first bytes did not settle (RUN_UNSETTLED), which goes on without it too when none is left,
        its serve told to refuse a run it finds (people.py). ``collects``: the collect of an early run, which spends a
        credit rather than a GPU run when one is left. A request that counts in no kind with a budget and spends no
        credit -> (None, None)."""
        asked = {kind: count for kind, count in (("build", int(builds) if builds is not REST_OF_HOUR else builds),
                                                 ("gpu_run", gpu_runs)) if count and self.limits[kind]}
        if not asked:
            return None, None
        now = self.clock()
        with self._mu:
            theirs = self._stamps.setdefault(person, {})
            credits = self._credits.setdefault(person, collections.deque())
            _expire(credits, now)
            spent = None
            if collects and "gpu_run" in asked and credits:
                spent = credits.popleft()           # its build paid for this run already
                del asked["gpu_run"]
            over, strip = [], False
            for kind, count in list(asked.items()):
                stamps = theirs.setdefault(kind, collections.deque())
                _expire(stamps, now)
                limit = self.limits[kind]
                left = limit - len(stamps)
                if count is REST_OF_HOUR:
                    count = asked[kind] = max(left, 1)
                if count > limit:
                    over.append(OverBudget(kind, limit, None, asked=count, left=left))
                elif count > left:
                    if kind == "gpu_run" and (arms or unsettled):
                        strip = True                # it goes on, without its run
                        del asked[kind]
                        continue
                    # enough frees once the oldest (count - left) are an hour old
                    over.append(OverBudget(kind, limit, stamps[count - left - 1] + HOUR_S - now,
                                           asked=count, left=left))
            if over:
                if spent is not None:
                    credits.appendleft(spent)
                # it can go only once each of its kinds has room, so it is told the later one, and never first
                return None, max(over, key=lambda refusal: math.inf if refusal.frees_in_s is None
                                 else refusal.frees_in_s)
            for kind, count in asked.items():
                theirs[kind].extend([now] * count)
            armed = arms and not strip and "gpu_run" in asked     # its credit is left by publish()
        return Ticket(person, asked, now, armed=armed, spent=spent, strip=strip), None

    def publish(self, ticket):
        """Leave the credit of a build that armed an early run (Ticket.armed) for its collect to spend, now that the
        build goes to its serve. Not before: a collect could spend the credit of a build whose body never came or that
        admission refused, which then kept no GPU run or gave its charge back, and so run for
        free."""
        if not ticket.armed or ticket.published:
            return
        with self._mu:
            credits = self._credits.setdefault(ticket.person, collections.deque())
            bisect.insort(credits, ticket.at)           # oldest first, as _expire reads them
            ticket.published = True

    def give_back_run(self, ticket):
        """Uncount the GPU run of a request whose serve found it asks for none, which the front charged as its first
        bytes did not settle its run (RUN_UNSETTLED): as main charged its parse, it costs no GPU run and, for a build,
        leaves no credit (people.py publishes one only after its serve's answer). Its counts change under the lock, as
        answer_cut's give_back reads them under it at a release's restart, and the run is given back once
        the lock is released, as give_back takes it again."""
        with self._mu:
            runs = ticket.counts.pop("gpu_run", 0)
            ticket.armed = False
        if runs:
            self.give_back(Ticket(ticket.person, {"gpu_run": runs}, ticket.at))

    def give_back(self, ticket):
        """Uncount a request that never reached its person's serve (refused by admission, its client gone), with the
        credit it left or spent."""
        with self._mu:
            theirs = self._stamps.get(ticket.person, {})
            for kind, count in ticket.counts.items():
                for _ in range(count):
                    with contextlib.suppress(ValueError):
                        theirs.get(kind, collections.deque()).remove(ticket.at)
            credits = self._credits.get(ticket.person)
            if credits is None:
                return
            if ticket.published:
                with contextlib.suppress(ValueError):
                    credits.remove(ticket.at)
            if ticket.spent is not None:
                credits.append(ticket.spent)
                self._credits[ticket.person] = collections.deque(sorted(credits))

    def forget(self, person):
        """Drop a deleted account's counts, from the file too, at once."""
        with self._mu:
            self._stamps.pop(person, None)
            self._credits.pop(person, None)
        self.save(now=True)

    def _people(self):
        """{person: {kind: wall-clock times}} of the last hour, newest person first, dropping from memory every count
        an hour old and everyone left with none."""
        now, offset = self.clock(), self.wall() - self.clock()
        people = []
        with self._mu:
            for person in list(self._stamps):
                theirs = self._stamps[person]
                for kind in list(theirs):
                    _expire(theirs[kind], now)
                    if not theirs[kind]:
                        del theirs[kind]
                if theirs:
                    newest = max(stamps[-1] for stamps in theirs.values())
                    people.append((newest, person, {kind: [round(at + offset, 3) for at in stamps]
                                                    for kind, stamps in theirs.items()}))
                else:
                    del self._stamps[person]
        return [(person, kinds) for _newest, person, kinds in sorted(people, key=lambda p: p[0], reverse=True)]

    def _document(self):
        """The file's document: every person with a count in the last hour, or, past FILE_MAX_BYTES, the people with
        the latest counts that fit. Each person's part is measured as json writes it, so the whole is no larger."""
        kept, size, everyone = {}, len(json.dumps({"schema": SCHEMA, "people": {}})), self._people()
        for person, kinds in everyone:
            piece = len(json.dumps({person: kinds}))
            if size + piece > FILE_MAX_BYTES:
                break                               # never an older person's counts in place of a newer one's
            kept[person], size = kinds, size + piece
        cut = len(kept) < len(everyone)
        if cut and not self._said_full:
            print(f"[people] the hourly budget's file keeps the {len(kept)} people of {len(everyone)} with the latest "
                  f"counts, to stay within {FILE_MAX_BYTES} bytes; the others' counts last until this front stops",
                  file=sys.stderr, flush=True)
        self._said_full = cut
        return {"schema": SCHEMA, "people": kept}

    def save(self, now=False):
        """Write the counts to ``path`` when they differ from what it holds, at most each SAVE_EVERY_S unless
        ``now``, from the front's loop and at its close, never on a request's path. A file that would name nobody is
        removed, as `.presses.json` is. A write that fails is tried again next time and costs at most counts lost at a
        restart."""
        if self.path is None:
            return
        with self._write_mu:
            if not now and time.monotonic() - self._saved_at < SAVE_EVERY_S:
                return
            self._saved_at = time.monotonic()
            document = self._document()
            if document == self._written:
                return
            from rsi_core.io import atomic_write_json
            try:
                if document["people"]:
                    atomic_write_json(self.path, document, mode=0o600)
                else:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(self.path)
            except OSError:
                return
            self._written = document

    def _load(self):
        """The counts the file holds, as the front reads any file in the people directory (a regular one of at most
        FILE_MAX_BYTES, never through a link), on this process's monotonic clock: only known kinds with a budget, by
        valid person keys, at most the budget's number of the newest times. A time an hour old or more is dropped, and
        one in the future (the wall clock stepped back since it was written) counts as now, so it is kept a whole
        hour rather than lost. A missing, unreadable or malformed file starts empty and never refuses the start."""
        if self.path is None:
            return {}
        from ..nofollow import read_regular
        from .people import person_dir_ok
        try:
            document = json.loads(read_regular(self.path, max_bytes=FILE_MAX_BYTES))
        except (OSError, ValueError, RecursionError):
            return {}
        people = document.get("people") if isinstance(document, dict) and document.get("schema") == SCHEMA else None
        now, wall, stamps = self.clock(), self.wall(), {}
        for person, kinds in (people.items() if isinstance(people, dict) else ()):
            if not person_dir_ok(person) or not isinstance(kinds, dict):
                continue
            for kind, limit in self.limits.items():
                times = kinds.get(kind)
                if not limit or not isinstance(times, list):
                    continue
                ages = [max(0.0, wall - at) for at in times if _is_time(at)]
                kept = sorted(now - age for age in ages if age < HOUR_S)[-limit:]
                if kept:
                    stamps.setdefault(person, {})[kind] = collections.deque(kept)
        return stamps
