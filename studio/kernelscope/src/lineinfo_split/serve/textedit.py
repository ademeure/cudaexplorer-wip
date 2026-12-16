"""Whole-function SASS editing (docs/SASS_EDIT.md).

A draft names preserved rows ``[0xPC]`` and inserts ``[NEW]``; the whole draft is
reconciled against an immutable base through kerneltools.sassedit, sass_sched and
the nvdisasm oracle, and published as an immutable ``name.pN.cubin``. Inline
builds base on their active apply, never the marker twin. ``dump_only`` returns
the active listing; with ``base: true`` (or with no patch above the base) it
returns the base and its sha256, which an apply must echo; ``check_only`` and
``vsass.dry_run`` write nothing.
"""
from __future__ import annotations

import contextlib
import os
import re
import tempfile
import threading
from rsi_core import forksafe
import time
import traceback
from typing import Optional, Tuple

from kerneltools.vsass_edit import check_options as check_vsass_options

from .. import stages
from ..sasspatch import sha256_bytes
from . import background_work, edit_base, sched_setting
from .patches import (_find_cubin, _history_payload, _load_patches,
                      _generation, _locked_patches_update,
                      _no_cubin_refusal, _record_prebuilt_patch,
                      _sha256_file)
from .validate import (_OpConfig, _artifact_dir, _artifact_subdir, _ms,
                       _req_name, _sanitize_name, _symbol_part,
                       TRANSPORT_KEYS, unknown_keys)
# a pending launch runs in-process: the parent owns the op lock, stages are thread-local
from .run import run_launch
from .run.prepare import GuardedLaunch
from .textedit_vsass import _cuobjdump_regcount, _vsass_preprocess

#: how long an apply waits for the run it dispatched beside its gate; a run past it outlives the op
_PENDING_RUN_JOIN_S = 150.0


def prewarm_worker(arch, first_op_done=None, quiet_gate=None, data_dir=None) -> None:
    """Best-effort warmup: provenance, then the scheduler in the preset this
    serve's edits run without a sched of their own (``data_dir``'s setting,
    sched_setting.warm_preset). Waits for the first op and a quiet gate before
    each phase: scheduler loading holds the GIL."""
    import kerneltools.sassedit as se
    if first_op_done is not None:
        first_op_done.wait()
    if quiet_gate is not None:
        quiet_gate()
    se.prewarm_provenance()
    if arch and str(arch).startswith("sm_"):
        if quiet_gate is not None:
            quiet_gate()               # the probe may have outlived the lull
        se.prewarm_scheduler(int(str(arch)[3:].rstrip("a")),
                             sched_setting.warm_preset(data_dir))


# Shared dump lanes are read-only, snapshot outside the artifact directory (so
# they survive a concurrent delete), and need no scheduler warmup.
_SHARED_DUMP_WORKER = False


def mark_shared_dump_worker() -> None:
    global _SHARED_DUMP_WORKER
    _SHARED_DUMP_WORKER = True


def shared_dump_body(body) -> bool:
    """Only plain dumps may use the shared lane; columns, checks, runs, imports
    and vsass need the artifact lane."""
    if not isinstance(body, dict) or body.get("dump_only") is not True:
        return False
    if body.get("check_only"):
        return False
    return not any(k in body for k in ("vsass", "run", "import_format", "columns"))


def readonly_intent(body) -> bool:
    """Dump, check or dry-run intent cannot write; the dispatcher skips history mirroring."""
    if not isinstance(body, dict):
        return False
    if body.get("dump_only") or body.get("check_only") is True or body.get("sched_presets") is True:
        return True
    vs = body.get("vsass")
    return isinstance(vs, dict) and vs.get("dry_run") is True


def prewarm_dump_worker(arch, quiet_gate=None) -> None:
    """Best-effort shared-dump warmup: editing imports, provenance and schema,
    never the scheduler or assembler."""
    import kerneltools.sassedit as se
    if quiet_gate is not None:
        quiet_gate()
    if arch and str(arch).startswith("sm_"):
        se.warm(str(arch), sched_modes=(), assembler=False)
    else:
        se.prewarm_provenance()


_EDIT_WARMING: set = set()
_EDIT_WARMING_LOCK = forksafe.fresh(threading.Lock())


def _edit_warm_thread(sec, sm: int, preset: str) -> None:
    try:
        sec.warm("sm_%d" % sm, sched_modes=())
    except Exception:
        pass
    try:
        sec.prewarm_scheduler(sm, preset)
    except Exception:
        pass


def _op_sass_edit_warm(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Start warming the artifact worker after a shared dump and return at once.
    The daemon loads share the foreground toolchain locks, so nothing loads twice.
    ``inline_sass: true`` (a restart's warm-up, worker_pool.kick_edit_warm) instead warms what the
    kernel's first inline-SASS patch loads, in this op's tool roots and session
    (inline_sass_warm.warm_in_scope)."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    if body.get("inline_sass") is True:
        from .inline_sass_warm import warm_in_scope
        return 200, {"ok": True, "stage": "done", "op": "edit_warm", "name": name,
                     "inline_sass": warm_in_scope(cfg, name), "elapsed_ms": _ms(t0)}
    sec, refusal = _kbox_textedit()
    if refusal is not None:
        return refusal
    base = _find_cubin(cfg, name)
    if base is None:
        return _no_cubin_refusal(name, cfg)
    try:
        eb, _refusal = edit_base.resolve(cfg, name, _load_patches(cfg.workdir,
                                                                 name))
        if eb is not None:
            base = eb.path
    except Exception:
        pass                           # the compile's SM is the same one
    from pathlib import Path as _P
    try:
        sm = sec.sm_from_cubin(_P(base))
    except Exception:
        sm = None
    started = False
    if sm is not None:
        # the serve's global preset: a changed setting warms its own engine
        preset = sched_setting.warm_preset(cfg.data_dir)
        with _EDIT_WARMING_LOCK:
            if (int(sm), preset) not in _EDIT_WARMING:
                _EDIT_WARMING.add((int(sm), preset))
                started = True
        if started:
            # counted from before this reply, so the serve's next word from this worker shows the load
            # (background_work.start_warm_up)
            background_work.start_warm_up("edit-warm-sm%d" % int(sm), _edit_warm_thread, sec, int(sm), preset)
    return 200, {"ok": True, "stage": "done", "op": "edit_warm", "name": name,
                 "sm": sm, "started": started, "elapsed_ms": _ms(t0)}


_TEXTEDIT_SUBDIR = "textedits"

# closed vocabularies: an unknown key must not silently pick a default or apply
_RUN_VOCAB = frozenset({"grid", "block", "shmem", "args", "input", "input_checks", "dims",
                        "timeout", "bench", "phased_timing", "gpu_type", "compare", "ref",
                        "expected", "stored_launch", "remember", "readback",
                        "readback_elements", "readback_storage", "capture",
                        "session"})

_TOP_VOCAB = frozenset({"name", "function", "text", "edits", "base_sha256",
                        "dump_only", "vsass", "ctrl", "check_only", "run", "import_format",
                        "columns",
                        "read_only", "base", "rows", "sched",
                        "sched_presets", "cubin_sha256", "sched_force", "force_words"})
# the separate ask after an apply that found something: its patch under every preset (_sched_presets)
_PRESETS_VOCAB = frozenset({"name", "function", "sched_presets", "cubin_sha256"})
DUMP_COLUMNS = ("live", "bif")


def textedit_caps() -> dict:
    """The edit seam's capabilities for the UI, without running an edit."""
    sec, refusal = _kbox_textedit()
    if sec is None:
        return {"sass_textedit_available": False,
                "sass_textedit_unavailable_why": refusal[1]["error"]}
    try:
        av = sec.availability()
        cuda_edit, cuobjdump = av["cuda_edit"], av["cuobjdump"]
        cuobjdump_why = av["cuobjdump_why"]
        asm = av["assembler"]
        sched_ok = av["sched"]
        nvd = av["nvdisasm"]
        ok = cuda_edit and cuobjdump and asm and nvd
        out = {"sass_textedit_available": ok,
               "sass_textedit_sched_available": bool(ok and sched_ok),
               "sass_textedit_vsass_dry_run": True,
               "sass_textedit_pending_run": True,
               "sass_textedit_ctrl": bool(ok),
               "sass_import_available": bool(ok),
               "sass_textedit_check": bool(ok and sched_ok)}
        if not ok:
            if not cuda_edit:
                why = "cuda-edit repacker not available"
            elif not cuobjdump:
                why = "cuobjdump not available"
                if cuobjdump_why:
                    why += f" ({cuobjdump_why})"
            elif not asm:
                why = "sass_isa SASS assembler not available"
            else:
                why = "nvdisasm oracle not available"
            out["sass_textedit_unavailable_why"] = why
        return out
    except Exception as e:
        return {"sass_textedit_available": False,
                "sass_textedit_unavailable_why": f"{type(e).__name__}: {e}"}


def _kbox_textedit():
    """kerneltools.sassedit, or a structured import refusal."""
    from .validate import ensure_kerneltools_path
    ensure_kerneltools_path()
    try:
        import kerneltools.sassedit as sec
        return sec, None
    except ImportError as e:
        return None, (200, {
            "ok": False, "stage": "engine",
            "error": "kerneltools is not importable in the serve process "
                     f"({type(e).__name__}: {e}) — launch serve with "
                     "PYTHONPATH including studio/kerneltools/python "
                     "(the gateway start.sh does)"})


_DUMP_ROW = re.compile(r"^\s*\[(?:0x[0-9a-fA-F]+|NEW)\]\s*(?:\{[^}]*\}\s*)?(.*)$")


def _dump_opcodes(text: str) -> dict:
    from .sass_query_ops import opcode_counts
    rows = (m.group(1) for m in map(_DUMP_ROW.match, (text or "").splitlines()) if m)
    return opcode_counts(rows)


def strip_hsass_banner(text: str) -> str:
    """``text`` without its leading hsass banner lines (the reader ignores them too)."""
    if not isinstance(text, str) or not text.startswith("# qrc-human-sass"):
        return text
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        i += 1
    return "".join(lines[i:])


def _req_function(body: dict):
    function = body.get("function")
    if not isinstance(function, str) or not function:
        return None, (400, {
            "ok": False, "stage": "request",
            "error": "missing 'function' (the SASS kernel symbol whose whole "
                     "body is edited as text)"})
    # a source spelling (``k<float>``, ``ns::k``) is checked as the symbol it names: _function_symbol
    return function, None


def _function_sections(base_bytes: bytes) -> set:
    """Every function the cubin holds code for (its ``.text.<symbol>`` sections), device functions
    included; ValueError when unreadable."""
    from rsi_core.elf_sections import sections
    try:
        return {section.name[len(".text."):]
                for section in sections(base_bytes)
                if section.name and section.name.startswith(".text.")}
    except Exception as e:
        raise ValueError(f"cubin sections unreadable: {e}")


def _function_symbol(base_bytes: bytes, function: str, name: str):
    """The base cubin's symbol for ``function`` -> ``(symbol, refusal)``. A source name (``lt_k``)
    or a whole spelling (``k<float>``) names its symbol here as ktime's launch resolver takes it
    (launch/entry.py), so both ops accept the same names. An ambiguous name refuses; an unknown one,
    or a symbol table this cannot read, passes through for the editor to name or refuse. What
    reaches the editor is a symbol, never a shell metacharacter or a path separator."""
    from ..entries import cubin_symbols, resolve_among
    from .validate import _symbol_error
    try:
        # a function's exact symbol stays itself: a device function is no launchable entry, so
        # resolve_among would hand an entry overload of the same name its place
        symbol, why = (function, None) if function in _function_sections(base_bytes) \
            else resolve_among(cubin_symbols(base_bytes), function)
    except ValueError:
        symbol, why = None, None
    if why is None and symbol is None and ("::" in function or "<" in function):
        # as ktime refuses it: only c++filt's reading of the symbols gives such a spelling
        why = (f"function {function!r} matches no function in the cubin (a qualified or "
               "template name is matched through c++filt's reading of the symbols, so on a host "
               "without c++filt pass the mangled symbol)")
    if why is not None:
        return None, (200, {"ok": False, "stage": "resolve", "code": "unknown_function",
                            "name": name, "function": function, "error": why})
    symbol = symbol or function
    err = _symbol_error(symbol)
    if err is not None:
        return None, (400, {"ok": False, "stage": "request", "error": err})
    return symbol, None


def _function_scope(sec, base_bytes: bytes, function: str, body: dict, name: str):
    """``(function, body, scope, refusal)`` for a function inside a linked kernel: a whole-program
    link keeps each __noinline__ component in its kernel's text, so ``function`` (its symbol, with or without
    the ``$<kernel>$`` prefix, or its source name) names the kernel, and a dump is that kernel's rows the
    function covers, with ``rows`` read from the function's first row. A name two copies share (one
    component in two kernels) refuses, naming both symbols. An apply or a check of the function's rows gets
    ``_function_symbol`` (kerneltools.sassedit.linked_edit) and ``_function_rows``, so ``edits`` hunks index
    the function's rows as its dump does, and vsass, import_format or sched_force with it
    refuses ``function_in_kernel``. A dump gets ``_function_check``, so its check_only checks the function's rows
    alone. A name a kernel or any other function holds comes back as it was, with no scope."""
    from ..entries import resolve_among
    try:
        fns = sec.linked_functions(base_bytes)
    except (ValueError, AttributeError):
        return function, body, None, None

    def refuse(code, error, **extra):
        return function, body, None, (200, {"ok": False, "stage": "resolve", "code": code, "name": name,
                                             "function": function, "error": error, **extra})

    fns = [f for f in fns if f.size > 0]
    inside = [f for f in fns if f.layout == "whole-program"]
    hits = [f for f in fns if f.symbol == function]
    if not hits:
        # A kernel or a section's own function keeps a name first (``_function_symbol`` resolves it, as
        # before), even one an extern "C" component spells the same; only a name none of them holds is read
        # among the components, by its stripped symbol, then as a source name (``scope_comp``) the way
        # ktime's resolver reads one
        own = sorted({f.name for f in fns if f.layout != "whole-program"})
        symbol, why = resolve_among(own, function) if own else (None, None)
        if symbol is not None or why is not None:
            return function, body, None, None
        hits = [f for f in inside if f.name == function]
    if not hits:
        symbol, why = resolve_among(sorted({f.name for f in inside}), function) if inside else (None, None)
        if why is not None:
            return refuse("unknown_function", why)
        hits = [f for f in inside if f.name == symbol]
    if not hits or hits[0].layout != "whole-program" or any(f.layout != "whole-program" for f in hits):
        return function, body, None, None
    if len(hits) > 1:
        return refuse("ambiguous_function",
                      f"{function!r} names {len(hits)} copies of one function, one in each kernel that calls it; "
                      "name one by its symbol: " + ", ".join(f.symbol for f in hits))
    fn = hits[0]
    lo, hi = fn.rows
    scope = {"kernel": fn.section, "function": fn.name, "symbol": fn.symbol, "layout": fn.layout,
             "rows": [lo, hi], "offset": fn.offset, "bytes": fn.size}
    if not body.get("dump_only"):
        # an apply of the function's rows, in place, or its check (kerneltools.sassedit.linked_edit)
        unsupported = [k for k in ("vsass", "import_format", "sched_force", "force_words") if body.get(k)]
        if unsupported:
            return function, body, scope, (200, {
                "ok": False, "stage": "request", "code": "function_in_kernel", "name": name,
                "function": function, "scope": scope,
                "error": (f"{function!r} is a function inside the linked kernel {fn.section!r} (rows {lo} to "
                          f"{hi - 1}), and {', '.join(unsupported)} does not combine with an edit of one such "
                          "function yet (#5097)"),
                "hint": "send the function's rows, as a dump_only gives them, with no " + ", ".join(unsupported)})
        # _function_rows: the function's rows in its kernel's dump, which an edits request's hunks count from
        return fn.section, dict(body, _function_symbol=fn.symbol, _function_rows=[lo, hi]), scope, None
    # a dump's check_only checks the function's rows alone, as a check_only of the text a whole dump of it gives,
    # with the same ctrl, does
    body = dict(body, _function_check=(fn.symbol, [lo, hi]))
    rows = body.get("rows")
    if rows is None:
        window = [lo, hi]
        # the whole function: a dump an apply may take back, with its base_sha256
        body = dict(body, _function_whole=True)
    elif isinstance(rows, list) and len(rows) == 2 and all(isinstance(r, int) and not isinstance(r, bool)
                                                           for r in rows) and 0 <= rows[0] < rows[1] <= hi - lo:
        window = [lo + rows[0], lo + rows[1]]
    else:
        return function, body, scope, (200, {
            "ok": False, "stage": "request", "code": "bad_rows", "name": name, "function": function,
            "scope": scope,
            "error": f"rows must be [lo, hi] with 0 <= lo < hi <= {hi - lo}, counted from the function's first "
                     f"row (it has {hi - lo}); got {rows!r}"})
    return fn.section, dict(body, rows=window), scope, None


_REFUSING_ROWS = ("short", "illegal")


def check_verdict(report: Optional[dict], ctrl_mode: str = "auto", fold_input: bool = False) -> dict:
    """The check's hazard gate (``check.gate``, as the apply's allow_hazard=False
    sees it, then as its trial apply in ``check.fill`` left it) as a verdict.
    ``fold_input`` (the check of a text that changes the kernel) gives the input
    kernel's own findings as one warning line and the list ``input_findings``,
    where a check of an untouched kernel lists them as warnings, one line each. A
    refusal beats unavailable; a missing verdict fails
    closed. Under auto the apply ignores spans, so a refusing as-written view
    becomes ``as_written: "refuse"`` with its fix. ``ctrl_mode`` changes words only.
    A refusal's code is "hazard", or the rule's own code a check of one function
    inside a linked kernel names (linked_edit.check_function)."""
    rep = report if isinstance(report, dict) else {}
    gate = rep.get("gate") if isinstance(rep.get("gate"), dict) else {}
    verdict = gate.get("verdict")
    if verdict != "refuse" and (rep.get("ok") is not True or verdict != "ok"):
        fill = rep.get("fill") if isinstance(rep.get("fill"), dict) else {}
        if rep.get("ok") is True and fill.get("ok") is False and gate.get("error"):
            # the check ran, and its trial apply could not finish; the error says so
            why = str(gate["error"])
        elif rep.get("ok") is not True or verdict == "unavailable":
            why = ("the scheduler check did not run: "
                   f"{rep.get('error') or gate.get('error') or 'no report'}")
        else:
                # fail closed: a report with no gate verdict cannot say ok
            why = ("the check carries no hazard-gate verdict (check.gate."
                   f"verdict is {verdict!r}); kernelbox's text-edit --check "
                   "is older than this server")
        return {"verdict": "unavailable", "ok": False,
                "code": "check_unavailable", "error": why}
    fix = gate.get("fix") or ""
    if verdict == "ok":
        unverified = [str(w) for w in gate.get("warnings") or ()]
        # gate.input is every finding of the kernel before the edit, which the gate does not count against the
        # edit. It says nothing about which rows the edit touched, and its row numbers are the input's.
        carried = ["the input kernel already carries (not the edit's): " + str(h) for h in gate.get("input") or ()]
        input_findings = []
        if fold_input and len(carried) > 1:
            # after an edit they take one line of the warnings, and the whole list goes under input_findings, so
            # an agent reads a count instead of hundreds of lines and still has every finding
            input_findings = [str(h) for h in gate.get("input") or ()]
            carried = [f"the input kernel already carries {len(carried)} findings (not the edit's; their row "
                       f"numbers are the input's). The first: {input_findings[0]}. All of them are in "
                       "input_findings."]
        warnings = unverified + carried
        as_written = {}
        if gate.get("as_written") == "refuse":
            as_written = {"as_written": "refuse", "fix": fix}
            if ctrl_mode == "auto":
                # ok beside as_written "refuse" read as a contradiction, so the reply says why it is none
                as_written["note"] = (
                    "The apply would write this text, because auto mode sets the control bits of the rows it "
                    "schedules and ignores the spans as written. The finding in fix reads those spans, so it "
                    "would refuse only under ctrl mode \"pins\" or \"manual\".")
        return {"verdict": "ok", "ok": True, **as_written,
                **({"warnings": warnings} if warnings else {}),
                **({"input_findings": input_findings} if input_findings else {}),
                # the input's pairs left out of the warnings as the compiled kernel's own schedule
                **({"input_own_accepted": gate["input_own_accepted"]}
                   if gate.get("input_own_accepted") else {}),
                # auto pins nothing, so an unverified finding is the as-written view's
                **({"unverified": True}
                   if unverified and ctrl_mode != "auto" else {})}
    hazards = [str(h) for h in gate.get("hazards") or ()] or [fix]
    fix = fix or hazards[0]
    rows = [r for r in rep.get("rows") or ()
            if isinstance(r, dict) and r.get("verdict") in _REFUSING_ROWS]
    more = (f" (+{len(hazards) - 1} more in detail.hazards)"
            if len(hazards) > 1 else "")
    # a check of one function inside a linked kernel names the rule it could not prove, as its apply does
    return {"verdict": "refuse", "ok": False, "code": gate.get("code") or "hazard",
            "error": (f"refused: {fix}{more}. An apply of this text in "
                      f"{ctrl_mode!r} mode would refuse (the check wrote "
                      "nothing)"),
            "detail": {"fix": fix, "hazards": hazards,
                       "infeasibilities": list(rep.get("infeasibilities")
                                               or []),
                       **({"ldgsts_guard": list(rep["ldgsts_guard"])}
                          if rep.get("ldgsts_guard") else {}),
                       "rows": rows[:16]}}


_SCHED_REFUSAL_MARKS = ("scheduler-of-record", "found no valid schedule",
                        "needs spacing >=")


def _apply_refusal_code(err_text: str, kind: Optional[str] = None
                        ) -> Optional[str]:
    """``sched_refused`` for a scheduler or hazard refusal, else None; the
    structured hazard kind wins over the prose."""
    if kind == "hazard":
        return "sched_refused"
    if "unavailable" in err_text:
        return None
    return ("sched_refused"
            if any(m in err_text for m in _SCHED_REFUSAL_MARKS) else None)


# the counts by which an apply's text names a change from its base: kerneltools textedit_cubin's text diff
# (_textedit_diff) and the rows dehumanize-text reordered
_EDIT_COUNTS = ("added", "changed", "deleted", "ctrl_changed", "reordered_rows")


def _same_as_base_refusal(info: dict, base_sha: str, base_patch_id: int) -> dict:
    """The refusal of an apply whose bytes are its base's although its text names a change: it
    saves no patch and does not move the active patch, where a record would have made the base active
    again and the reply would have counted an edit that did not happen. The hint names the fact behind it.
    The words speak of this edit only: a pending build the dispatcher lands first may have moved it."""
    hint = None
    if info.get("ctrl_mode") == "auto" and info.get("spans_ignored"):
        hint = (f"ctrl mode auto ignores control spans ({info['spans_ignored']} here): ctrl "
                '{mode: "pins"} pins each row whose span changed, and {mode: "manual"} pins every row '
                "as written")
    elif info.get("pinned_rows_changed"):
        hint = (f"{len(info['pinned_rows_changed'])} pinned row(s) shipped another control word than the "
                "text wrote (pinned_rows_changed lists them)")
    return {"ok": False, "stage": "apply", "code": "same_as_base",
            "error": "the edit built the same bytes as its base, so it saved no patch and did not move the "
                     "active patch, although the counts in this reply name a change",
            **({"hint": hint} if hint else {}),
            **{k: info[k] for k in (*_EDIT_COUNTS, "ctrl_mode", "spans_ignored", "pinned_rows_changed")
               if k in info},
            "base_sha256": base_sha, "base_patch_id": base_patch_id}


def _is_patch_id(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def saved_patch_sha(cfg, name: str, pid) -> Optional[str]:
    """The sha256 the history records for ``pid``'s saved cubin, or None."""
    if not _is_patch_id(pid):
        return None
    try:
        rec = (_load_patches(cfg.workdir, name).get("patches")
               or {}).get(str(pid))
    except Exception:
        return None
    return rec.get("sha256") if isinstance(rec, dict) else None


def join_pending_run(thread, timeout, result, cancelled) -> dict:
    """Stop any unsent work when an inline SASS or text edit gives up waiting for its run."""
    thread.join(timeout=timeout)
    if "res" in result:
        return result["res"][1]
    cancelled.set()
    return {"ok": False, "stage": "dispatch", "code": "pending_run_timeout",
            "error": "The edit stopped waiting for its run. Check for a run already in progress before retrying."}


def label_pending_run(run_payload: dict, applied, *,
                      ran_sha: Optional[str] = None,
                      saved_sha: Optional[str] = None) -> dict:
    """Label a pending run with its saved patch only when the dispatched and
    persisted bytes agree; otherwise say the run executed unsaved bytes."""
    block = dict(run_payload)
    block["gate"] = "passed"
    # only dispatched pending bytes get a label; an original-side failure ran none
    ran = (run_payload.get("ok") is True
           or ("patch_id" in run_payload
               and run_payload["patch_id"] is None
               and run_payload.get("side") != "original"
               and run_payload.get("stage") != "request"))
    if ran and _is_patch_id(applied) and (ran_sha is None
                                          or saved_sha != ran_sha):
        block["patch_id"] = None
        block["unsaved_bytes"] = {
            "sha256": ran_sha,
            "note": (f"the run executed bytes that are not p{applied}'s saved "
                     f"cubin ({str(saved_sha or 'none')[:12]}… is recorded): "
                     "another operation replaced the working output before "
                     "the save, so this run is no evidence for p"
                     f"{applied}")}
        return block
    if not ran and run_payload.get("patch_id") == 0:
        block["patch_id"] = None     # never "the original"
    if _is_patch_id(applied) and ran:
        block["patch_id"] = applied
        rec = run_payload.get("run")
        cubins = rec.get("cubins") if isinstance(rec, dict) else None
        if isinstance(cubins, dict):
            block["run"] = dict(rec, cubins={
                k: (dict(v, patch_id=applied)
                    if k in ("executed", "patched")
                    and isinstance(v, dict)
                    and v.get("pending_apply") is True else v)
                for k, v in cubins.items()})
        if isinstance(run_payload.get("patched"), dict):
            block["patched"] = dict(run_payload["patched"],
                                    patch_id=applied)
    return block


# the hazard gate's override clause, which sched_force writes for floor and scoreboard findings
_HAZARD_OVERRIDE = re.compile(r"; --allow-hazard(?: \(MCP: allow_hazard=true\))? writes it anyway"
                              r"(?:, and the kernel may then compute wrong values)?")
# CLI guidance in the words an MCP caller can send
_CLI_WORDS = (
    (re.compile(r"\(insert without --stall/--wait-mask/--wr-barrier/--rd-barrier or a "
                r"span, text-edit --ctrl-mode[ =]auto\)"),
     '(write the rows without control spans, ctrl: {mode: "auto"})'),
    # the LDGSTS rule's refusal (ldgsts_guard.gate) and a cut walk's (truncated_refusal): no override writes
    # them; the hazard gate's: sched_force writes floor and scoreboard findings, and nothing else
    (re.compile(r"(the LDGSTS\)); --allow-hazard(?: \(MCP: allow_hazard=true\))? writes it anyway"),
     r"\1; sass_textedit has no override that writes it"),
    (re.compile(r"; --allow-hazard(?: \(MCP: allow_hazard=true\))? writes it anyway, marked UNCHECKED"
                r"(?:, and the kernel may then compute wrong values)?"),
     "; sass_textedit has no override that writes it"),
    # a check's reply gets it too, and a check takes no sched_force, so the words name the apply
    (_HAZARD_OVERRIDE,
     "; an apply with sched_force: true writes it anyway when every finding is a floor or scoreboard hazard, none "
     "at a place the walk could not follow, and the check ran whole, marked unverified, and the kernel may then "
     "compute wrong values"),
    (re.compile(r"--allow-hazard does not bypass this"), "no override bypasses this"),
    (re.compile(r"; --(?:sched-)?allow-fence-reorder writes it anyway \(stamped\)"),
     "; sass_textedit has no override that writes it"),
    (re.compile(r"--ctrl-mode[ =]([a-z_]+)"), r'ctrl: {mode: "\1"}'),
    (re.compile(r"(?<![\w-])--wait-mask\b"), "the span's B field"),
    (re.compile(r"(?<![\w-])--wr-barrier\b"), "the span's W field"),
    (re.compile(r"(?<![\w-])--rd-barrier\b"), "the span's R field"),
    (re.compile(r"(?<![\w-])--stall\b"), "the span's S field"),
    (re.compile(r"(?<![\w-])--allow-hazard\b(?: \(MCP: allow_hazard=true\))?"),
     "a hazard override (sass_textedit has none for this)"),
    (re.compile(r", marked UNCHECKED\b"), ""),   # sass_textedit has no override that writes one
)
# an edit of one function inside a linked kernel refuses sched_force (_function_scope), so no override writes
# a hazard finding there
_FUNCTION_WORDS = tuple((rx, "; sass_textedit has no override that writes it") if rx is _HAZARD_OVERRIDE
                        else (rx, sub) for rx, sub in _CLI_WORDS)
_TRIAL_WORDS = tuple((rx, sub.replace("sass_textedit has no override that writes it",
                                       "a fixed-size trial can use force_words")
                            .replace("no override bypasses this", "sched_force does not bypass this")
                            .replace("a hazard override (sass_textedit has none for this)", "sched_force"))
                     for rx, sub in _CLI_WORDS)
_RAW_LOGS = ("stderr", "stdout")


def _mcp_words(obj, depth: int = 0, words=_CLI_WORDS):
    """Translate CLI guidance in place, except raw tool logs."""
    if depth > 12:
        return obj
    if isinstance(obj, str):
        for rx, sub in words:
            obj = rx.sub(sub, obj)
        return obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k not in _RAW_LOGS:
                obj[k] = _mcp_words(v, depth + 1, words)
    elif isinstance(obj, list):
        obj[:] = [_mcp_words(v, depth + 1, words) for v in obj]
    return obj


# work folders and snapshot files on the serve that belong only to a server-side edit/apply, the inline SASS
# apply's own work folder among them (<kernel>/inlinesass/.op.*, inline_sass_ops.engine_inputs)
_WORK_FOLDER = re.compile(
    r"/kbox-textedit-\d+/|/kbox_(?:textedit|textdump|fnedit)_|/kbox_[A-Za-z0-9_]+_out_|/qrc_apply_project_prewrite_"
    r"|/inlinesass/\.op\."
)
_TEB_CUBIN = re.compile(r"/[^/\s'\"]*\.teb\.[^/\s'\"]+\.cubin$")
_QUOTED_WORK_PATH = re.compile(r"(?<![^\s(\[,=])(['\"])(/[^'\"\n]+)\1")
_PATH_WORD = re.compile(r"(?<![^\s(\[,=])(['\"]?)(/[^\s'\"]*)")


def _shorten_path_fragment(raw_path: str) -> str | None:
    path, colon, rest = raw_path.partition(":")
    if path.startswith("//") or path.endswith("/"):
        return None
    name = os.path.basename(path)
    if not name or not (_WORK_FOLDER.search(path) or _TEB_CUBIN.search(path)):
        return None
    return name + colon + rest


def _short_work_path(m) -> str:
    """Shorten a path inside an edit's work folder or temporary snapshot to its basename, keeping
    anything that starts with ``//``, ends with a trailing slash, or names no work folder before its
    first colon unchanged."""
    quote, word = m.group(1), m.group(2)
    short = _shorten_path_fragment(word)
    if short is None:
        return m.group(0)
    return quote + short


def _short_quoted_work_path(m) -> str:
    quote, inner = m.group(1), m.group(2)
    short = _shorten_path_fragment(inner)
    if short is None:
        return m.group(0)
    return quote + short + quote


def _short_work_text(text: str) -> str:
    """``text`` with each path in a work folder cut to its file's name."""
    if not (_WORK_FOLDER.search(text) or ".teb." in text):
        return text
    text = _QUOTED_WORK_PATH.sub(_short_quoted_work_path, text)
    return _PATH_WORD.sub(_short_work_path, text)


def short_work_paths(obj, depth: int = 0):
    """Name a file in the edit's work folder by its own name everywhere in the reply: in its error, and in
    the detail, the check report, the narration and the tool logs it carries. The folder is on the serve, so a
    person cannot open it and its path tells them nothing. The SASS pane still turns ``edited.hsass:5:`` into a
    row of its gutter, and every path outside a work folder, a tool binary's among them, stays. The text edit's
    reply and the inline SASS apply's (inline_sass_ops._op_inline_sass) both pass through it. It returns new
    dicts and lists, so a record or a background tail that shares one with the reply keeps its real paths."""
    if depth > 12:
        return obj
    if isinstance(obj, str):
        return _short_work_text(obj)
    if isinstance(obj, dict):
        return {k: short_work_paths(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [short_work_paths(v, depth + 1) for v in obj]
    return obj


# what an edit of an import whose check is final and unverified is marked with in the verdict store
_UNVERIFIED_IMPORT = "unverified import"

# sched_force: the apply's allow_hazard (kerneltools.sassedit.edit_gate.SCHED_FORCE), which writes
# floor and scoreboard findings and refuses all else, and the mark a patch it wrote with a finding carries
# wherever it is shown (the unverified_schedule carriers: docs/design/UNVERIFIED_SCHEDULE.md)
_SCHED_FORCE = "sched"
_FORCED_REASON = "forced past the scheduler's floor and scoreboard check"
# why a sched_force apply's bytes are not verified: its relaxed context's reason, true whether or not it
# wrote a finding, and, when it wrote one, the verdict store's reason for the allow_hazard kind it
# records, which explain() gives in place of that kind's general words
_FORCE_SET_WHY = "sched_force was set on an apply that made these bytes"
_FORCED_WHY = "sched_force wrote this patch past the scheduler's floor and scoreboard check"
_WORDS_WHY = "force_words kept the requested bits without requiring the scheduler or register budget to approve"


def _forcing(sec, body: dict):
    """The context a sched_force apply runs in: relaxed, as a forced inline-SASS build is, so nothing
    written inside is recorded verified (kerneltools.sassedit relaxed), not even when it wrote no finding."""
    if body.get("force_words") is True:
        return sec.relaxed(_WORDS_WHY)
    return sec.relaxed(_FORCE_SET_WHY) if body.get("sched_force") is True else contextlib.nullcontext()


def _forced_hazards(body: dict, info: dict) -> list:
    """The findings this apply's sched_force wrote (its HAZARD lines); none, and it shipped what an apply
    without it would have."""
    if body.get("sched_force") is not True:
        return []
    return [str(h) for h in (info or {}).get("hazards") or () if str(h).startswith("HAZARD")]


def _forced_mark(hazards: list) -> dict:
    """A forced patch's unverified_schedule, with the findings it wrote."""
    return {"kind": "sched_forced", "reason": _FORCED_REASON, "deps": [], "findings": list(hazards),
            "note": "sched_force wrote the findings listed under findings."}


def _word_mark(info: dict) -> dict:
    return {"kind": "sched_forced", "reason": _WORDS_WHY, "deps": [],
            "findings": list(info["findings"]), "note": info["warning"],
            "force_words": True, "forced_rows": info["forced_rows"]}


def _word_trial_offer(body, available, want_regcount):
    if not available or body.get("force_words") or body.get("_function_symbol") or want_regcount is not None:
        return {}
    return {"force_words_available": True,
            "hint": "For an unverified trial, keep all slots and set force_words to true. "
                    "Omit check_only, run, sched, sched_force and pins. Use RAW=0x and 32 hex digits for a whole word."}


def _held_refusal(cfg: _OpConfig, name: str, pj: dict, sha: str) -> Optional[str]:
    """Why a forced write of the bytes ``sha`` names must not be made, when the kernel already holds them as the
    history would reuse them (patches._state_with_bytes, which checks the state is whole): that state's
    record and version would not take the force's mark, and the store's unverified record would land on its bytes
    for good. None when nothing holds them. A lookup that fails refuses too, since the history's own lookup after
    the write may succeed and reuse a state."""
    from .patches import _state_with_bytes
    try:
        held = _state_with_bytes(cfg, name, pj, sha, os.path.realpath(os.path.join(cfg.workdir, name)),
                                 checked=True)
    except Exception as e:  # noqa: BLE001 - a forced write is never made without this answer
        return (f"the kernel's saved states could not be read ({type(e).__name__}), so whether one already holds "
                "the forced bytes is unknown; no patch saved")
    if held is None:
        return None
    pid, rec = held
    if pid is None:
        return (f"the forced edit made the bytes version {rec.get('version_id')} already holds; no patch saved, "
                "so that version's verdict stands")
    return (f"the forced edit made the bytes p{pid} already holds; no patch saved, so p{pid}'s verdict stands: "
            f"activate p{pid} instead")


def _import_hold(answer) -> Optional[Tuple[str, bool]]:
    """``(why, final)`` when an edit of an import must not read verified, decided before the
    apply from the answer of the import's own check (import_ops.ensure_checked): the edit's
    words alone could read verified through another cubin with the same words and other
    attributes. ``final`` marks the edit unverified for good; otherwise nothing is recorded
    verified now, and once a later check verifies the import, the same edit reads verified.
    None for a verified import, or a kernel that is not imported."""
    if answer is None or (isinstance(answer, dict) and answer.get("state") == "verified"):
        return None
    if not isinstance(answer, dict):
        return "its import is not checked yet", False
    why = str(answer.get("why") or "")
    if answer.get("final") is True:
        return "its import is unverified: %s" % (why or "the check failed"), True
    if answer.get("differs"):
        what = "register counts differ" if "register counts" in why else "code differs"
        return "its import's %s from this build (checking again)" % what, False
    if not why or why == "not checked yet":
        return "its import is not checked yet", False
    return "its import's check could not finish: %s" % why, False


def _holding(sec, hold):
    """The context an edit of an import is applied in: while ``hold`` stands, nothing written
    inside is recorded verified (kerneltools.sassedit relaxed)."""
    return sec.relaxed(hold[0]) if hold else contextlib.nullcontext()


def _keep_import_why(sec, patched: bytes, hold) -> None:
    """Keep why a held edit is not verified, for every later reader (verdict_explain); a final
    answer's reason explains the edit's "unverified import" mark. A store that fails keeps the
    apply's own reason, and the bytes read unverified either way."""
    if hold is None:
        return
    try:
        sec.record_why(bytes(patched), hold[0], kinds=[_UNVERIFIED_IMPORT] if hold[1] else ())
    except Exception:
        traceback.print_exc()


def _with_import_why(verdict: dict, answer) -> dict:
    """An unverified edit of an imported kernel also says why the import itself is unverified,
    by the answer its apply went by."""
    if verdict.get("state") == "verified" or not isinstance(answer, dict) \
            or answer.get("state") == "verified" or not answer.get("why"):
        return verdict
    return dict(verdict, import_why=str(answer["why"]))


def _op_sass_textedit(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Whole-function SASS text edit: the posted rows (with control spans) replace the function through the oracle-gated transaction (docs/SASS_EDIT.md)."""
    code, payload = _sass_textedit_start(cfg, body)
    scope = payload.get("scope") if isinstance(payload, dict) else None
    in_linked = isinstance(scope, dict) and scope.get("layout") == "whole-program"
    words = _FUNCTION_WORDS if in_linked else _TRIAL_WORDS if payload.get("force_words_available") else _CLI_WORDS
    _mcp_words(payload, words=words)
    payload = short_work_paths(payload)
    vs = body.get("vsass") if isinstance(body, dict) else None
    if (isinstance(vs, dict) and vs.get("dry_run") is True
            and isinstance(payload, dict)):
        # preview intents never mutate; a dump's op wins
        payload.setdefault("op", "dry_run")
    elif (isinstance(body, dict) and body.get("check_only") is True
            and isinstance(payload, dict)):
        payload.setdefault("op", "check")
    return code, payload


def _sass_textedit_start(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Resolve and snapshot the edit base, then dump, check, dry-run, or gate,
    persist and activate the edit. Refusals pass verbatim."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    function, ferr = _req_function(body)
    if ferr is not None:
        return ferr
    # a misspelled check_only/dump_only must not apply
    err = unknown_keys(body, _TOP_VOCAB, "sass_textedit", name=name,
                       function=function)
    if err is not None:
        return err
    if "sched_presets" in body or "cubin_sha256" in body:
        return _sched_presets(cfg, body, name, function, t0)
    if "force_words" in body:
        ctrl, vsass = body.get("ctrl"), body.get("vsass")
        if type(body["force_words"]) is not bool or body["force_words"] and (
                body.get("dump_only") or body.get("check_only") or "run" in body
                or body.get("sched_force") or "sched" in body
                or isinstance(ctrl, dict) and ctrl.get("mode") == "pins"
                or isinstance(vsass, dict) and vsass.get("dry_run")):
            return 400, {"ok": False, "stage": "request", "code": "bad_request",
                         "name": name, "function": function,
                         "error": "force_words must be true or false. Use true for a fixed-size apply without "
                                  "a check, dump, dry run, run, sched, sched_force or pins. "
                                  "It keeps the controls as written and marks the result unverified."}
    if body.get("sched") is not None:
        # this edit's own preset: a typo refuses before any work
        try:
            sched_setting.edit_level(None, body["sched"])
        except ValueError as e:
            return 400, {"ok": False, "stage": "request", "code": "sched_mode",
                         "name": name, "function": function, "error": str(e)}
    if "sched_force" in body and (not isinstance(body["sched_force"], bool) or body["sched_force"] and (
            body.get("dump_only") or body.get("check_only"))):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "name": name, "function": function,
                     "error": "'sched_force' is true or false, and true goes with an apply, without dump_only or "
                              "check_only, and not with an edit of one function inside a linked kernel: it writes "
                              "the edit's findings anyway, marked unverified, when every finding is a floor or "
                              "scoreboard hazard, none at a place the walk could not follow, and the check ran "
                              "whole"}
    if "base" in body and (body["base"] is not True or body.get("dump_only") is not True
                           or "read_only" in body):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "name": name, "function": function,
                     "error": "'base: true' goes with dump_only, without read_only: it "
                              "dumps the edit base and its base_sha256 instead of the "
                              "active patch"}
    if "read_only" in body and (
            body["read_only"] is not True or body.get("dump_only") is not True
            or body.get("check_only") or "text" in body or "vsass" in body):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "name": name, "function": function,
                     "error": "'read_only: true' goes with dump_only alone: it "
                              "reads the listing as it is and carries no "
                              "base_sha256, so nothing can be applied from it"}
    if "columns" in body:
        cols = body["columns"]
        if not body.get("dump_only") or not isinstance(cols, list) or not cols \
                or not all(c in DUMP_COLUMNS for c in cols):
            return 400, {"ok": False, "stage": "request", "code": "bad_request",
                         "name": name, "function": function,
                         "error": f"'columns' goes with dump_only: a list of "
                                  f"{', '.join(DUMP_COLUMNS)} (live: occupied registers, "
                                  f"bif: global-load bytes in flight per warp), got {cols!r}"}
    rows_err = row_window(body, None)[1]
    if rows_err is not None:
        return rows_err
    base = _find_cubin(cfg, name)
    if base is None:
        return _no_cubin_refusal(name, cfg)
    if shared_dump_body(body):
        # a shared dump must not recreate an artifact being deleted
        dir_err = _existing_artifact_dir_refusal(cfg.workdir, name)
    else:
        _artifact, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return 200, {"ok": False, "stage": "persist", "error": dir_err}
    sec, refusal = _kbox_textedit()
    if refusal is not None:
        return refusal
    # Generation before bytes, rechecked under the publication lock: the other
    # order can stamp a new generation onto old bytes during a recompile.
    pj = _load_patches(cfg.workdir, name)
    base_gen = _generation(pj)
    # from this same history; never edit a marker twin
    eb, refusal = edit_base.resolve(cfg, name, pj)
    stack = pj.get("stack") or []
    top = int(stack[-1]) if stack else 0
    edit_base_id = eb.patch_id if eb is not None else None
    edit_base_kind = eb.kind if eb is not None else None
    # a plain dump shows the active patch, read only, unless it asks for the edit base
    if body.get("read_only") is True or (
            body.get("dump_only") is True and body.get("base") is not True
            and refusal is None and top != eb.patch_id):
        # a read-only dump shows the active bytes, twins included
        twin = refusal is not None and refusal[1].get("code") == "inline_sass_twin"
        if refusal is not None and not twin:
            return refusal
        path = base
        if top:
            from .patches import _record_cubin_path
            path, why = _record_cubin_path(cfg, name, pj["patches"][str(top)])
            if why is not None:
                return 200, {"ok": False, "stage": "resolve-cubin", "name": name,
                             "patch_id": top,
                             "error": f"the active patch p{top} is not an intact "
                                      f"immutable history node ({why})",
                             "hint": "dump_only with base: true reads the edit base instead, "
                                     "which is what an apply edits"}
        blocks = int(refusal[1].get("blocks") or 1) if twin else eb.blocks
        eb, refusal = edit_base.EditBase(path, top, "marker-twin" if twin
                                         else "active", blocks), None
    if refusal is not None:
        return refusal
    base = eb.path
    # read once; every later step reads this private snapshot
    try:
        with open(base, "rb") as f:
            base_bytes = f.read()
    except OSError as e:
        return 200, {"ok": False, "stage": "read", "name": name,
                     "function": function,
                     "error": f"cannot read base cubin: {e}",
                     "elapsed_ms": _ms(t0)}
    base_sha = sha256_bytes(base_bytes)
    function, body, scope, ferr = _function_scope(sec, base_bytes, function, body, name)
    if ferr is not None:
        return ferr
    function, ferr = _function_symbol(base_bytes, function, name)
    if ferr is not None:
        return ferr
    art_dir = _snapshot_dir(cfg, base, body)
    # SIGKILL skips finally: sweep abandoned snapshots
    with contextlib.suppress(OSError):
        for fn in os.listdir(art_dir):
            if fn.startswith(".teb.") and fn.endswith(".cubin"):
                p = os.path.join(art_dir, fn)
                with contextlib.suppress(OSError):
                    # 24 h: another serve may hold one until its op timeout
                    if time.time() - os.path.getmtime(p) > 86400:
                        os.unlink(p)
    fd, snap = tempfile.mkstemp(dir=art_dir, prefix=".teb.", suffix=".cubin")
    try:
        try:
            f = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with f:
            f.write(base_bytes)
        code, payload = _sass_textedit_snapped(cfg, body, t0, name, function,
                                               snap, base, base_sha, base_gen, sec,
                                               eb, pj, edit_base_id, edit_base_kind)
        if scope is not None and isinstance(payload, dict):
            # an apply's own scope (placement, range, changed_outside) extends the resolver's
            payload["scope"] = {**scope, **(payload.get("scope") or {})}
            # the reply names the component by its symbol, never its kernel: a client that sends it back
            # edits this one copy of the component, not the whole kernel with the component's rows alone
            if "function" in payload:
                payload["function"] = scope["symbol"]
            if payload.get("op") == "dump" and "n_instructions" in payload:
                payload["n_instructions"] = scope["rows"][1] - scope["rows"][0]
        return code, payload
    finally:
        with contextlib.suppress(OSError):
            os.unlink(snap)


_ROW_PC = re.compile(r"^\s*\[0x([0-9a-fA-F]+)\]")


def row_window(body: dict, text: Optional[str]):
    """``rows`` -> ``((text, lo, hi, n, first_pc, last_pc) or None, refusal or None)``: the dump's
    rows lo <= idx < hi (the nth ``[0x<pc>]`` row is idx n), with the lines between them. With no
    text it only checks the shape, and that rows came with dump_only."""
    from . import listing_src
    rows = body.get("rows")
    if rows is None:
        return None, None
    lines = (text or "").splitlines(keepends=True)
    at = [i for i, ln in enumerate(lines) if _ROW_PC.match(ln)]
    omit = "or omit rows for the whole function"
    if body.get("dump_only") is not True:
        err = listing_src._bad(f"'rows' goes with dump_only, got {rows!r}",
                               f"send dump_only: true, rows: [lo, hi], {omit}")
    else:
        window, err = listing_src.rows_window(body, len(at) if text is not None else 1 << 62, omit)
    if err is not None:
        return None, (err[0], dict(err[1], code="bad_rows"))
    if text is None:
        return None, None
    lo, hi = window
    start = at[lo - 1] + 1 if lo else 0
    end = at[hi - 1] + 1 if hi < len(at) else len(lines)
    pc = [int(_ROW_PC.match(lines[at[i]]).group(1), 16) for i in (lo, hi - 1)]
    return ("".join(lines[start:end]), lo, hi, len(at), pc[0], pc[1]), None


_BASE_WORDS = {"compile": "the compile", "inline-sass": "the inline SASS apply",
               "marker-twin": "the inline SASS marker twin"}


def dump_state(eb: "edit_base.EditBase", sha: str, read_only: bool, active: int,
               edit_base_id: Optional[int]) -> str:
    """One line naming the bytes a dump read, so the base and a patch are never confused."""
    pid = eb.patch_id or 0
    what = _BASE_WORDS.get(eb.kind) or ("the compile" if not pid else "the active patch")
    head = f"p{pid}, {what} (cubin sha256 {sha[:12]})"
    if not read_only:
        tail = "; the edit base, so an apply sends the whole function edited with this base_sha256"
        if active and active != pid:
            tail += f"; p{active} is active, and dump_only without base reads it"
        return head + tail
    if edit_base_id is not None and edit_base_id != pid:
        return (head + f"; read only: an edit is relative to the edit base p{edit_base_id}, "
                "and dump_only with base: true returns its text and base_sha256")
    return head + "; read only: no base_sha256"


def dump_columns(cfg: _OpConfig, name: str, function: str, patch_id: int, text: str,
                 want) -> dict:
    """TSV live-register / bytes-in-flight columns by dump address; only when
    every dumped address and opcode matches the listing."""
    from .. import sassmemory
    from . import listing_src
    L, err = listing_src.load(cfg, {"name": name, "function": function, "patch_id": patch_id},
                              "sass_textedit")
    if err is not None:
        return {"columns_absent": f"no listing for p{patch_id}: {err[1].get('error')}"}
    n = L.n
    _ic, _sass, addr = L.by_idx(tail=True)        # a dump prints the hidden tail too
    # a changed cubin can reuse the PCs with other instructions
    dumped = {}
    for ln in text.splitlines():
        m = _ROW_PC.match(ln)
        if m:
            body = re.sub(r"\{[^{}]*\}", " ", ln[m.end():]).replace(";", " ").split()
            body = body[1:] if body and body[0].startswith("@") else body
            dumped[int(m.group(1), 16)] = body[0] if body else ""
    mine = {}
    for i in range(n):
        if addr[i] is not None:
            w = (_sass[i] or "").replace(";", " ").split()
            w = w[1:] if w and w[0].startswith("@") else w
            mine[addr[i]] = w[0] if w else ""
    if dumped != mine:
        return {"columns_absent": f"the rows of p{patch_id}'s listing ({len(mine)}) are not the "
                                  f"dump's ({len(dumped)}): no column is shown for other rows"}
    live = L.flow.get("live_counts")
    live = live if isinstance(live, list) and len(live) == n else None
    # the pane's faces: "512" exact, "512?" an estimate, "0" none, "?" unknown, "-" the hidden dead tail
    bif = sassmemory.faces_by_idx(L.insns, L.flow, n) if "bif" in want else None
    cols = [c for c in DUMP_COLUMNS if c in want]
    lines = ["idx\taddr\t" + "\t".join(cols)]
    for i in range(n):
        if addr[i] is None:
            continue
        lv = live[i] if live is not None else None
        cell = {"live": str(lv) if isinstance(lv, int) and not isinstance(lv, bool) else "?",
                "bif": "?" if bif is None else bif[i]}
        lines.append(f"{i}\t0x{addr[i]:x}\t" + "\t".join(cell[c] for c in cols))
    out = {"columns": "\n".join(lines) + "\n"}
    if "live" in want and live is None:
        out["columns_note"] = "live: the flow has no liveness counts (nvdisasm -plr gave none): '?'"
    return out


def _existing_artifact_dir_refusal(workdir: str, name: str):
    """Confinement check of an existing artifact dir, without creating it."""
    path = os.path.join(workdir, name)
    if not os.path.lexists(path):
        return None
    if os.path.islink(path) or not os.path.isdir(path):
        return (f"refusing artifact directory {name!r}: it is a symlink or "
                "not a directory")
    root = os.path.realpath(workdir)
    if not (os.path.realpath(path) + os.sep).startswith(root + os.sep):
        return (f"refusing artifact directory {name!r}: it resolves outside "
                "the server workdir")
    return None


_DUMP_SNAPSHOT_SUBDIR = ".sassdump-snapshots"


def _snapshot_dir(cfg: _OpConfig, base: str, body) -> str:
    """Artifact-lane snapshots sit beside the base; shared dumps use the workdir
    or temp root, away from the artifact directory."""
    if not shared_dump_body(body):
        return os.path.dirname(base) or "."
    d = os.path.join(cfg.workdir, _DUMP_SNAPSHOT_SUBDIR)
    try:
        os.makedirs(d, mode=0o700, exist_ok=True)
        if not os.path.islink(d) and os.path.isdir(d):
            return d
    except OSError:
        pass
    return tempfile.gettempdir()


def input_source(base_kind: str, imported: bool) -> str:
    """Who wrote the edit base's words: "compiler" for a compile, "import" for an imported cubin, and
    "inline SASS build" for an inline-SASS apply's cubin."""
    if base_kind != "compile":
        return "inline SASS build"
    return "import" if imported else "compiler"


def compiled_input(cfg: _OpConfig, name: str, eb: "edit_base.EditBase", base_sha: str) -> bool:
    """Is the edit base this serve's own compile of the kernel, word for word as ptxas wrote it? Only
    then may a conservative_edits edit keep the compiler's own pairs (kerneltools textedit_cubin's
    ``input_compiled``). True only when all of these hold: the base is the compile, with no inline SASS
    apply and no patch under it; the kernel is no import (no import record, no import index row, and an
    artifact that is no import's); and the kernel's build record names these very bytes (a build writes
    its cubin's sha256 into its artifact, recompile_persist). Anything missing or unreadable answers
    False, so an edit of an import, of an earlier patch or of an inline SASS build keeps its gate."""
    if eb.kind != "compile" or eb.patch_id:
        return False
    try:
        from .. import import_artifact, versions
        from . import artifact_parse
        from .import_records import is_imported
        if is_imported(cfg, name) is not None:
            return False
        art = artifact_parse.load(versions.artifact_path(cfg.data_dir, name))    # shared: read only
        return (isinstance(art, dict) and not import_artifact.is_import(art)
                and isinstance(base_sha, str) and len(base_sha) == 64 and art.get("cubin_sha256") == base_sha)
    except Exception:  # noqa: BLE001 - unknown is not compiled
        return False


# whose a finding is when kerneltools proved the input has this very pair; the person's own inline
# SASS build stays theirs
_INPUT_WHOSE = {"compiler": "compiled", "import": "imported"}


def owned_findings(sched_verify: dict, source: str) -> dict:
    """The apply's advisory floor check, each flagged row saying whose it is: ``whose`` "compiled" (or
    "imported") when the edit base came from ``source`` "compiler" (or "import") and kerneltools proved
    the input has this very pair (``input_pair``: the same finding on the same row, and every row from
    its producer to it unedited), else "yours"; ``placed_by`` ``source`` for a word the input already
    had, and ``compiled_findings`` the count of findings that are not "yours". With no flagged row it
    is returned as it came."""
    rows = sched_verify.get("rows")
    if not rows:
        return sched_verify
    out = []
    for r in rows:
        r = dict(r, whose=_INPUT_WHOSE.get(source, "yours") if r.get("input_pair") else "yours")
        if r.get("placed_by") == "input":
            r["placed_by"] = source
        out.append(r)
    return dict(sched_verify, rows=out,
                compiled_findings=sum(1 for r in out if r["whose"] != "yours"))


def _sched_presets(cfg: _OpConfig, body: dict, name: str, function: str, t0: float) -> Tuple[int, dict]:
    """The separate ask ``{name, function, sched_presets: true, cubin_sha256}``, for a client to send
    after it has shown an apply's reply whose advisory floor check found something: the bytes that
    apply made (a saved patch, or the compile when the apply reused it as patch 0), found by their
    ``cubin_sha256``, checked under every product preset's floors: ``rows`` ``[{idx, presets, short_why}]``,
    ``presets_unchecked`` and ``presets_ms`` (kerneltools ``preset_floor_checks``). An apply never runs
    it, so an apply costs one preset's check; this ask loads the other presets' engines in the kernel's
    own worker, one after another. It writes nothing."""
    def refuse(code, error, status=200):
        return status, {"ok": False, "stage": "request" if status == 400 else "sched_presets",
                        "op": "sched_presets", "code": code, "name": name, "function": function,
                        "error": error, "elapsed_ms": _ms(t0)}
    sha = body.get("cubin_sha256")
    # the transport's keys and the dispatcher's own "_" keys are not the ask's (patches._extra_keys)
    extra = [k for k in body if k not in _PRESETS_VOCAB and k not in TRANSPORT_KEYS and not str(k).startswith("_")]
    if body.get("sched_presets") is not True or extra or not isinstance(sha, str):
        return refuse("bad_request", "'sched_presets: true' goes with name, function and cubin_sha256 "
                                     "alone: it checks the patch an apply answered with that "
                                     "cubin_sha256 under every preset's floors", 400)
    pj = _load_patches(cfg.workdir, name)
    if pj.get("_load_error"):
        return refuse("unknown_patch", "this kernel's patch history could not be read, so no saved patch can be "
                                       "found by its cubin_sha256")
    rec = next((r for r in (pj.get("patches") or {}).values()
                if isinstance(r, dict) and r.get("sha256") == sha.lower()), None)
    if rec is not None:
        from .patches import _record_cubin_path
        path, why = _record_cubin_path(cfg, name, rec)
        if why is not None:
            return refuse("unknown_patch", "the saved patch with that cubin_sha256 is not intact")
    else:
        # an apply that made the compile's own bytes reuses it as patch 0, which has no record
        path = _find_cubin(cfg, name)
    data = None
    if path:
        with contextlib.suppress(OSError):
            with open(path, "rb") as f:
                data = f.read()
    if data is None and rec is not None:
        return refuse("unknown_patch", "the saved patch with that cubin_sha256 could not be read")
    # the bytes read are the ones checked, so a cubin replaced since cannot pass for the patch
    if data is None or sha256_bytes(data) != sha.lower():
        return refuse("unknown_patch", "no saved patch or readable compile of this kernel has that "
                                       "cubin_sha256: send the cubin_sha256 of the apply's reply")
    sec, refusal = _kbox_textedit()
    if refusal is not None:
        return refusal
    try:
        known = function in _function_sections(data)
    except ValueError:
        known = False
    if not known:
        # an apply to a function inside a linked kernel answers with the function's own symbol
        # (_function_scope), and its edit (linked_edit) reports no advisory floor findings, so it has none to ask about
        inside = None
        with contextlib.suppress(ValueError, AttributeError):
            inside = next((f for f in sec.linked_functions(data) if f.symbol == function), None)
        if inside is not None:
            return refuse("function_in_kernel", f"{function!r} is a function inside the linked kernel "
                                                f"{inside.section!r}, and an apply to such a function reports "
                                                "no advisory floor findings yet (#5097), so it has none to compare "
                                                "across the presets")
        return refuse("unknown_function", f"function {function!r} has no code in that patch: send "
                                          "the function of the apply's reply")
    try:
        got = sec.preset_floor_checks(data, function)
    except Exception as e:  # noqa: BLE001 - the page shows the line, the apply stands
        return refuse("sched_presets_failed",
                      f"the presets' floor checks did not run ({type(e).__name__})")
    return 200, {"ok": True, "op": "sched_presets", "name": name, "function": function,
                 "cubin_sha256": sha.lower(), **got, "elapsed_ms": _ms(t0)}


def _norm_ctrl_span(span: str) -> str:
    s = span.strip()
    if not (s.startswith("{") and s.endswith("}")):
        s = "{" + s.strip("{}").strip() + "}"
    return s


def _has_ctrl_span(s: str) -> bool:
    return bool(re.search(r"\{[^{}]*\}", s or ""))


def _validate_edit_hunks(raw_edits) -> Tuple[Optional[list], bool, Optional[str]]:
    """Validate `edits` hunk shapes statically; returns `(edits, has_ctrl, error)`."""
    if not isinstance(raw_edits, list) or not raw_edits or len(raw_edits) > 256:
        return None, False, "'edits' must be a non-empty list of 1..256 hunk objects"
    has_ctrl = False
    for idx, h in enumerate(raw_edits):
        if not isinstance(h, dict):
            return None, False, f"edits[{idx}] must be an object, got {type(h).__name__}"
        keys = set(h)
        if keys in ({"row", "replace"}, {"row", "replace", "ctrl"}):
            row = h["row"]
            if isinstance(row, bool) or not isinstance(row, int) or row < 0:
                return None, False, f"edits[{idx}].row must be a non-negative integer"
            rep = h["replace"]
            if not isinstance(rep, str) or not rep.strip():
                return None, False, f"edits[{idx}].replace must be a non-empty string"
            if _has_ctrl_span(rep):
                has_ctrl = True
            if "ctrl" in h:
                if not isinstance(h["ctrl"], str) or not h["ctrl"].strip():
                    return None, False, f"edits[{idx}].ctrl must be a non-empty string"
                has_ctrl = True
        elif keys == {"row", "ctrl"}:
            row = h["row"]
            if isinstance(row, bool) or not isinstance(row, int) or row < 0:
                return None, False, f"edits[{idx}].row must be a non-negative integer"
            if not isinstance(h["ctrl"], str) or not h["ctrl"].strip():
                return None, False, f"edits[{idx}].ctrl must be a non-empty string"
            has_ctrl = True
        elif keys == {"after", "insert"}:
            after = h["after"]
            if isinstance(after, bool) or not isinstance(after, int) or after < -1:
                return None, False, f"edits[{idx}].after must be an integer >= -1"
            ins = h["insert"]
            if isinstance(ins, str):
                items = [ins]
            elif isinstance(ins, list) and ins and all(isinstance(x, str) and x.strip() for x in ins):
                items = ins
            else:
                return None, False, f"edits[{idx}].insert must be a non-empty string or list of non-empty strings"
            if not any(x.strip() for x in items) or any(not x.strip() for x in items):
                return None, False, f"edits[{idx}].insert contains an empty line"
            if any(_has_ctrl_span(x) for x in items):
                has_ctrl = True
        elif keys == {"delete"}:
            dl = h["delete"]
            if isinstance(dl, bool):
                return None, False, f"edits[{idx}].delete must be an int or list of ints"
            if isinstance(dl, int):
                if dl < 0:
                    return None, False, f"edits[{idx}].delete row must be >= 0"
            elif isinstance(dl, list) and dl and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in dl):
                pass
            else:
                return None, False, f"edits[{idx}].delete must be a non-negative int or non-empty list of non-negative ints"
        else:
            return None, False, (
                f"edits[{idx}] has unsupported keys {sorted(keys)}; expected one of "
                "{row, replace[, ctrl]}, {row, ctrl}, {after, insert}, or {delete}"
            )
    return raw_edits, has_ctrl, None


def _format_inserted_line(raw: str) -> str:
    s = raw.strip()
    if re.match(r"^(?:\[(?:NEW|0x[0-9a-fA-F]+)\]|[A-Za-z_.$][\w.$]*\s*:(?!:))", s):
        return s
    return f"[NEW] {s}"


def _apply_edit_hunks(base_text: str, edits: list) -> Tuple[Optional[str], Optional[list], Optional[str]]:
    """Apply validated hunk edits against stripped base dump text; returns `(text, hunk_diff, error)`."""
    lines = base_text.splitlines(keepends=True)
    at = [i for i, ln in enumerate(lines) if _ROW_PC.match(ln)]
    n_rows = len(at)
    if not n_rows:
        return None, None, "base dump contains no [0xPC] instruction rows"

    replaces: dict = {}
    ctrl_only: dict = {}
    deleted: set = set()
    inserts: dict = {}
    hunk_diff: list = []

    for h in edits:
        if "replace" in h:
            r = h["row"]
            if r >= n_rows:
                return None, None, f"edit row {r} out of range (0..{n_rows - 1})"
            if r in replaces or r in deleted or r in ctrl_only:
                return None, None, f"conflicting edits targeting row {r}"
            replaces[r] = (h["replace"].strip(), h.get("ctrl"))
        elif "ctrl" in h:
            r = h["row"]
            if r >= n_rows:
                return None, None, f"edit row {r} out of range (0..{n_rows - 1})"
            if r in replaces or r in deleted or r in ctrl_only:
                return None, None, f"conflicting edits targeting row {r}"
            ctrl_only[r] = _norm_ctrl_span(h["ctrl"])
        elif "after" in h:
            a = h["after"]
            if a >= n_rows:
                return None, None, f"edit after={a} out of range (-1..{n_rows - 1})"
            raw_ins = [h["insert"]] if isinstance(h["insert"], str) else list(h["insert"])
            inserts.setdefault(a, []).extend(_format_inserted_line(x) for x in raw_ins)
        elif "delete" in h:
            dl = [h["delete"]] if isinstance(h["delete"], int) else list(h["delete"])
            for r in dl:
                if r >= n_rows:
                    return None, None, f"delete row {r} out of range (0..{n_rows - 1})"
                if r in replaces or r in deleted or r in ctrl_only:
                    return None, None, f"conflicting edits targeting row {r}"
                deleted.add(r)

    new_lines = list(lines)
    for r, (rep, opt_ctrl) in sorted(replaces.items()):
        li = at[r]
        old_ln = lines[li].rstrip("\r\n")
        m = re.match(r"^(\s*\[0x[0-9a-fA-F]+\]\s*)", old_ln)
        prefix = m.group(1) if m else ""
        if re.match(r"^\s*\[(?:NEW|0x[0-9a-fA-F]+)\]", rep):
            if opt_ctrl is not None:
                rm = re.match(r"^(\s*\[(?:NEW|0x[0-9a-fA-F]+)\]\s*)(?:\{[^{}]*\}\s*)?(.*)$", rep)
                if rm:
                    new_row = f"{rm.group(1)}{_norm_ctrl_span(opt_ctrl)} {rm.group(2)}"
                else:
                    new_row = rep
            else:
                new_row = rep
        else:
            body_rep = re.sub(r"^\{[^{}]*\}\s*", "", rep) if opt_ctrl is not None else rep
            cpart = f"{_norm_ctrl_span(opt_ctrl)} " if opt_ctrl is not None else ""
            new_row = f"{prefix}{cpart}{body_rep}"
        new_lines[li] = new_row + ("\n" if lines[li].endswith("\n") else "")
        hunk_diff.append({"op": "replace", "row": r, "before": old_ln.strip(), "after": new_row.strip()})

    for r, cspan in sorted(ctrl_only.items()):
        li = at[r]
        old_ln = lines[li].rstrip("\r\n")
        m = re.match(r"^(\s*\[0x[0-9a-fA-F]+\]\s*)(?:\{[^{}]*\}\s*)?(.*)$", old_ln)
        if not m:
            return None, None, f"row {r} has unexpected format for ctrl edit: {old_ln!r}"
        new_row = f"{m.group(1)}{cspan} {m.group(2)}"
        new_lines[li] = new_row + ("\n" if lines[li].endswith("\n") else "")
        hunk_diff.append({"op": "ctrl", "row": r, "before": old_ln.strip(), "after": new_row.strip()})

    for r in sorted(deleted):
        li = at[r]
        old_ln = lines[li].rstrip("\r\n")
        new_lines[li] = ""
        hunk_diff.append({"op": "delete", "row": r, "before": old_ln.strip(), "after": None})

    line_idx_to_row = {li: r for r, li in enumerate(at)}
    out_parts: list = []
    if -1 in inserts:
        for ins_ln in inserts[-1]:
            out_parts.append(ins_ln + "\n")
            hunk_diff.append({"op": "insert", "row": -1, "before": None, "after": ins_ln})
    for li, chunk in enumerate(new_lines):
        if chunk:
            out_parts.append(chunk)
        r = line_idx_to_row.get(li)
        if r is not None and r in inserts:
            for ins_ln in inserts[r]:
                out_parts.append(ins_ln + "\n")
                hunk_diff.append({"op": "insert", "row": r, "before": None, "after": ins_ln})

    return "".join(out_parts), hunk_diff, None


def _sass_textedit_snapped(cfg: _OpConfig, body: dict, t0: float, name: str,
                           function: str, base: str, orig_base: str,
                           base_sha: str, base_gen: int,
                           sec, eb: "edit_base.EditBase",
                           pj: dict, edit_base_id: Optional[int] = None,
                           edit_base_kind: Optional[str] = None
                           ) -> Tuple[int, dict]:
    """Consume one immutable base snapshot; generation and inline parent are
    compared again at publication, so later bytes never mix in."""
    def request_refusal(error):
        return 400, {"ok": False, "stage": "request", "name": name,
                     "function": function, "error": error}

    # this edit's preset (body sched), else the serve's sched_default as kerneltools' global level, which
    # kerneltools resolves with its own KG_SCHED_DEFAULT, its default and the pinned switch. A dump
    # schedules nothing, so a bad stored setting refuses only the calls that schedule.
    sched_opts, sched_err = {}, None
    exact_words = body.get("force_words") is True
    if not exact_words:
        try:
            sched_opts = sched_setting.edit_level(cfg.data_dir, body.get("sched"))
        except ValueError as e:
            sched_err = str(e)

    def sched_reply(info) -> dict:
        got = sched_setting.edit_report((info or {}).get("sched") if isinstance(info, dict) else None)
        return {"sched": got} if got else {}

    # a function inside a linked kernel is checked and applied on its rows alone (linked_edit)
    fn_kw = {"function": body["_function_symbol"]} if body.get("_function_symbol") else {}
    # the serve's own word that the base is ptxas's output, never a request's: under conservative_edits
    # the compiler's own pairs then keep ptxas's spacing (reply sched.accepted). Decided once, so the
    # check's trial apply is the apply, and asked only of an edit that can use it: compiled_input parses
    # the kernel's artifact, which a dump and an edit under any other preset must not pay for.
    own_kw = {}
    if not exact_words and not fn_kw and not sched_err and not body.get("dump_only"):
        with contextlib.suppress(ValueError):
            preset = sched_setting.resolve(cfg.data_dir, [("edit", body.get("sched"))],
                                           allowed=sched_setting.EDIT_SCHED_MODES)[0].spelling
            if preset == "conservative_edits" and compiled_input(cfg, name, eb, base_sha):
                own_kw = {"input_compiled": True}

    def check_text(text, **options):
        if sched_err:
            raise ValueError(sched_err)
        # allow_hazard=False as the apply below passes it, so the check's trial apply is that apply
        with stages.span("sched_check"):
            _, checked = sec.textedit_cubin(
                base, text, kernel=function, check_only=True, allow_hazard=False,
                **sched_opts, **options, **fn_kw, **({} if "function" in options else own_kw))
        return checked

    run_params = body.get("run")
    if run_params is not None:
        if not isinstance(run_params, dict):
            return request_refusal("'run' must be an object (the sassrun "
                                   "launch vocabulary: grid, block, shmem, "
                                   "args, input, dims, timeout, bench, "
                                   "gpu_type, compare, stored_launch, "
                                   "remember) or absent")
        unknown = sorted(set(run_params) - _RUN_VOCAB)
        if unknown:
            return request_refusal(f"unknown 'run' option(s) {unknown} — "
                                   f"known: {', '.join(sorted(_RUN_VOCAB))}")
        if body.get("dump_only") or (isinstance(body.get("vsass"), dict)
                                     and body["vsass"].get("dry_run")
                                     is True):
            return request_refusal("'run' cannot combine with dump_only or "
                                   "vsass.dry_run — a dry run/dump "
                                   "dispatches nothing")
    has_edits = "edits" in body
    validated_edits = None
    edits_has_ctrl = False
    if has_edits:
        if "text" in body or body.get("dump_only") is True or "import_format" in body:
            return request_refusal("'edits' cannot combine with 'text', 'dump_only', or 'import_format'")
        validated_edits, edits_has_ctrl, e_err = _validate_edit_hunks(body.get("edits"))
        if e_err is not None:
            return request_refusal(e_err)

    ctrl_opts = body.get("ctrl")
    ctrl_explicit = "ctrl" in body
    if ctrl_opts is None:
        if ctrl_explicit:
            return request_refusal("'ctrl' must be an object ({spans: bool, "
                                   "mode: auto|pins|manual}) or absent — "
                                   "explicit null is refused")
        ctrl_opts = {}
    if not isinstance(ctrl_opts, dict):
        return request_refusal("'ctrl' must be an object ({spans: bool, "
                               "mode: auto|pins|manual}) or absent"
                               + (" — use {\"spans\": true} (bare ctrl: true is KernelBox's spelling)"
                                  if isinstance(ctrl_opts, bool) else ""))
    unknown_ctrl = sorted(set(ctrl_opts) - {"spans", "mode"})
    if unknown_ctrl:
        return request_refusal(f"unknown 'ctrl' option(s) {unknown_ctrl} — "
                               "known: spans, mode")
    ctrl_spans = ctrl_opts.get("spans", bool(has_edits and edits_has_ctrl))
    if not isinstance(ctrl_spans, bool):
        return request_refusal("'ctrl.spans' must be a boolean (true dumps every "
                               "row with its {S.. Y W.. R.. B..} control span)")
    # hunks that write control spans pin them unless ctrl names a mode: auto would drop them, so a
    # ctrl: {spans: true} with no mode (as the refusal of a bare ctrl: true suggests) keeps them too
    default_mode = "pins" if (has_edits and edits_has_ctrl) else "auto"
    ctrl_mode = ctrl_opts.get("mode", default_mode)
    if ctrl_mode not in sec.CTRL_MODES:
        return request_refusal("'ctrl.mode' must be one of auto|pins|manual "
                               "(auto: spans ignored, the scheduler fills changed "
                               "rows; pins: a changed or !-marked span pins its "
                               "row; manual: every row pinned as written)")
    if exact_words:
        ctrl_mode = "manual"
    check_only = body.get("check_only", False)
    if not isinstance(check_only, bool):
        return request_refusal("'check_only' must be a boolean (true takes the "
                               "text's control words as written and returns the "
                               "scheduler-of-record's disagreements WITHOUT "
                               "writing anything)")
    if run_params is not None and check_only:
        return request_refusal("'run' cannot combine with check_only — a check "
                               "dispatches nothing")

    if body.get("dump_only"):
        try:
            text, info = sec.dump_kernel_text(base, kernel=function,
                                              ctrl=ctrl_spans)
        except Exception as e:
            return 200, {"ok": False, "stage": "dump", "name": name,
                         "function": function,
                         "error": f"{type(e).__name__}: {e}",
                         "elapsed_ms": _ms(t0)}
        text = strip_hsass_banner(text)
        # only artifact lanes warm the scheduler
        if not _SHARED_DUMP_WORKER:
            try:
                from pathlib import Path as _P
                _sm = sec.sm_from_cubin(_P(base))
                if _sm is not None:
                    sec.prewarm_scheduler(int(_sm), sched_setting.warm_preset(cfg.data_dir))
            except Exception:
                pass
        regcount = None
        try:
            with open(base, "rb") as f:
                regcount = sec.declared_regcount(f.read(),
                                                 kernel=info["kernel"]) or None
            if regcount is None:
                regcount = _cuobjdump_regcount(base, info["kernel"])
        except Exception:
            regcount = None            # advisory: the dump still succeeds
        # a dump is base-relative: name the active patch so its edit is not dropped
        active = pj["stack"][-1] if pj.get("stack") else 0
        check = None
        if check_only:
            try:
                if body.get("_function_check"):
                    # a function inside a linked kernel: the check of its rows, whole even when ``rows`` dumps
                    # part of them, as a check_only of the text a whole dump of it gives, with the same ctrl,
                    # runs it (linked_edit.check_function). A dump reads no vsass or import_format.
                    symbol, whole = body["_function_check"]
                    win, err = row_window(dict(body, rows=whole), text)
                    if win is None:
                        raise ValueError(f"the function's rows {whole} are not rows of the dump: {err[1]['error']}")
                    cinfo = check_text(win[0], function=symbol, ctrl_mode=ctrl_mode)
                else:
                    cinfo = check_text(text)
                check = cinfo.get("check")
                check_sched = sched_reply(cinfo)
                if check_sched and isinstance(check, dict):
                    check = dict(check, **check_sched)
            except Exception as e:
                check = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        cols = None
        if body.get("columns"):
            cols = dump_columns(cfg, name, info["kernel"], eb.patch_id or 0, text,
                                body["columns"])
        win, rows_err = row_window(body, text)
        if rows_err is not None:
            return rows_err
        window = {}
        whole_function = bool(body.get("_function_whole"))
        if win is not None:
            text, lo, hi, n_rows, first_pc, last_pc = win
            window = {"window": f"rows {lo} to {hi - 1} of {n_rows} (idx; [0x{first_pc:x}] to "
                                f"[0x{last_pc:x}])" + (
                                    ": one function's rows, which an apply takes back" if whole_function
                                    else ", read only, because an apply needs the whole function")}
            if cols and "columns" in cols:
                tsv = cols["columns"].splitlines()
                cols["columns"] = "\n".join(
                    tsv[:1] + [ln for ln in tsv[1:] if lo <= int(ln.split("\t", 1)[0]) < hi]) + "\n"
        read_only = eb.kind in ("active", "marker-twin") or (win is not None and not whole_function)
        return 200, {"ok": True, "stage": "done", "op": "dump",
                     "state": dump_state(eb, base_sha, read_only, active,
                                         edit_base_id),
                     **window,
                     "name": name,
                     "function": info["kernel"], "text": text,
                     **(cols or {}),
                     "n_instructions": info["n_instructions"],
                     "opcodes": _dump_opcodes(text),
                     **({"read_only": True} if read_only
                        else {"base_sha256": base_sha}),
                     **({"warning": "read only: this is "
                                    + (f"p{eb.patch_id}, an edit built on "
                                       if eb.patch_id else "")
                                    + "the inline SASS marker twin, with "
                                    "placeholder loops where the __sass__ "
                                    "blocks go; an edit builds on an inline "
                                    "SASS apply"}
                        if eb.kind == "marker-twin" else {}),
                     # base_* is what an edit is relative to (as the state line says), and
                     # shown_* the active patch a read-only dump shows when that differs
                     **({"base_patch_id": edit_base_id, "base_kind": edit_base_kind,
                         "shown_patch_id": eb.patch_id, "shown_kind": eb.kind}
                        if read_only and edit_base_id is not None and edit_base_id != eb.patch_id
                        else {"base_patch_id": eb.patch_id, "base_kind": eb.kind}),
                     **({"inline_sass_blocks": eb.blocks}
                        if eb.blocks else {}),
                     "ctrl_spans": bool(ctrl_spans),
                     **({"check": check,
                         "verdict": check_verdict(check)["verdict"]}
                        if check is not None else {}),
                     **({"active_patch": active} if active else {}),
                     **({"regcount": regcount} if regcount else {}),
                     "elapsed_ms": _ms(t0)}

    # an apply or edits request echoes the dump's base sha BEFORE dumping or applying hunks: malformed is 400, stale 409
    def _verify_base_sha():
        want_sha = body.get("base_sha256")
        if not isinstance(want_sha, str) or len(want_sha) != 64 \
                or any(ch not in "0123456789abcdef" for ch in want_sha.lower()):
            return request_refusal("apply requires a 'base_sha256' (the 64-hex stamp "
                                   "returned by a dump_only fetch with base: true) — "
                                   "re-open the batch editor to obtain it")
        if want_sha.lower() != base_sha:
            return 409, {"ok": False, "stage": "stale", "name": name,
                         "function": function, "base_sha256": base_sha,
                         "base_patch_id": eb.patch_id,
                         "error": (
                             f"this text was fetched from another base than the "
                             f"listing's, which is now p{eb.patch_id}, an inline "
                             f"SASS build — reopen the SASS editor to edit "
                             f"p{eb.patch_id}" if eb.patch_id else
                             "the artifact's base cubin changed since this "
                             "text was fetched (a recompile?) — re-open the "
                             "batch editor to edit against the current base")}
        return None

    hunk_diff = None
    if has_edits:
        sha_err = _verify_base_sha()
        if sha_err is not None:
            return sha_err
        try:
            dump_ctrl = bool(ctrl_spans or edits_has_ctrl)
            dumped_text, _dinfo = sec.dump_kernel_text(base, kernel=function, ctrl=dump_ctrl)
            dumped_text = strip_hsass_banner(dumped_text)
            if body.get("_function_rows"):
                # a function inside a linked kernel: its hunks count rows from the function's first row, as its
                # dump gives them, and the apply takes the function's rows alone (linked_edit)
                win, rows_err = row_window(dict(body, dump_only=True, rows=body["_function_rows"]), dumped_text)
                if rows_err is not None:
                    return rows_err
                dumped_text = win[0]
        except Exception as e:
            return 200, {"ok": False, "stage": "dump", "name": name,
                         "function": function,
                         "error": f"{type(e).__name__}: {e}",
                         "elapsed_ms": _ms(t0)}
        text, hunk_diff, h_err = _apply_edit_hunks(dumped_text, validated_edits)
        if h_err is not None or text is None:
            return request_refusal(h_err or "failed to apply edit hunks")
    else:
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            return 400, {"ok": False, "stage": "request",
                         "error": "missing/empty 'text' (the edited whole-kernel "
                                  "SASS), or pass 'dump_only': true, 'base': true to "
                                  "fetch it"}
        sha_err = _verify_base_sha()
        if sha_err is not None:
            return sha_err

    if "import_format" in body:
        if body["import_format"] not in ("listing", "hsass"):
            return 400, {"ok": False, "stage": "request",
                         "error": "import_format must be listing or hsass"}
        try:
            from ..sass_transfer import normalize_upload
            from ..nvtools import disasm
            original_text, _ = sec.dump_kernel_text(base, kernel=function)
            original_insns = [ins for ins in disasm(base, include_labels=True)
                              if ins.func == function]
            text = normalize_upload(text, original_text, original_insns,
                                    function=function, format=body["import_format"])
        except Exception as e:
            return 200, {"ok": False, "stage": "import", "name": name,
                         "function": function, "error": str(e),
                         "elapsed_ms": _ms(t0)}

    vs_report = None
    want_regcount = None
    vsass_opts = body.get("vsass")
    if vsass_opts is None:
        if "vsass" in body:
            return request_refusal("'vsass' must be an object or absent — "
                                   "explicit null is refused")
        vsass_opts = {}
    # the one option check kbox's text-edit runs too; an unknown preview key must not fall
    # through to a real write
    bad_opts = check_vsass_options(vsass_opts)
    if bad_opts:
        return request_refusal(bad_opts)
    dry_run = vsass_opts.get("dry_run", False)
    from .. import vsass as _vs
    named_spans = None
    if _vs.has_vsass_syntax(text):
        if dry_run:     # where the draft itself names registers, before the expansion replaces the text
            named_spans = _vs.named_spans(text)
        try:
            text, vs_report, want_regcount = _vsass_preprocess(
                base, function, text, vsass_opts,
                workdir=cfg.workdir, name=name)
        except _vs.VsassError as e:
            # keep the preview intent so history hooks skip it; a dry run's refusal lists the named spans too, so the
            # SASS editor page shows it only for a draft that names a register
            return 200, {"ok": False, "stage": "vsass", "name": name,
                         "function": function, "error": str(e),
                         "hint": 'help {topic: "vsass"}: the virtual-register syntax',
                         **({"op": "dry_run", "named_spans": named_spans} if dry_run else {}),
                         **({"vsass_line": e.line}
                            if e.line is not None else {}),
                         "elapsed_ms": _ms(t0)}
        except MemoryError:
            raise
        except Exception as e:
            # structured, but the traceback is logged
            traceback.print_exc()
            return 200, {"ok": False, "stage": "vsass", "name": name,
                         "function": function,
                         "error": f"{type(e).__name__}: {e}",
                         **({"op": "dry_run", "named_spans": named_spans} if dry_run else {}),
                         "elapsed_ms": _ms(t0)}

    if dry_run:
        # `syntax` is has_vsass_syntax's verdict, and `named_spans` where the draft names registers (line and columns):
        # the SASS editor page asks for them for a draft that may name a register, keeps those lines out of its lint,
        # and paints each name's ghost there
        return 200, {
            "ok": True, "stage": "done", "op": "dry_run", "name": name,
            "function": function, "base_sha256": base_sha,
            "vsass": dict(vs_report, syntax=True, named_spans=named_spans) if vs_report is not None else {
                "mapping": {}, "syntax": False,
                "note": "this text uses no vsass syntax — an apply would "
                        "reconcile it against the base verbatim"},
            "text": text,
            **({"regcount_patch": want_regcount}
               if want_regcount is not None else {}),
            "elapsed_ms": _ms(t0)}

    if check_only:
        if fn_kw and want_regcount is not None:
            # The apply sets the declared count to want_regcount where it is lower or unread (below), and a
            # check of one function judges the bytes without that change, so it refuses that case for now
            #. A count it cannot read fails the check at that stage.
            try:
                with open(base, "rb") as f:
                    have = sec.declared_regcount(f.read(), kernel=function)
            except Exception as e:
                return 200, {"ok": False, "stage": "regcount", "op": "check", "name": name, "function": function,
                             "error": f"allocation needs regcount {want_regcount}, and the kernel's declared count "
                                      f"could not be read: {type(e).__name__}: {e}",
                             "vsass": vs_report, "elapsed_ms": _ms(t0)}
            if not have or want_regcount > have:
                return 200, {
                    "ok": False, "stage": "request", "op": "check", "code": "function_in_kernel", "name": name,
                    "function": function, "vsass": vs_report, "elapsed_ms": _ms(t0),
                    "error": (f"the allocation of the text of {fn_kw['function']!r} needs a register count of "
                              f"{want_regcount}, and a check of one function inside a linked kernel does not judge "
                              "that yet (#5283)")}
        try:
            cinfo = check_text(text, ctrl_mode=ctrl_mode)
        except Exception as e:
            return 200, {"ok": False, "stage": "check", "op": "check",
                         "name": name, "function": function, "error": f"{e}",
                         **_word_trial_offer(body, getattr(e, "force_words_available", False), want_regcount),
                         **({"vsass": vs_report} if vs_report else {}),
                         "elapsed_ms": _ms(t0)}
        report = cinfo.get("check") or {}
        # a text that changes the kernel folds the input's own findings into one line; a check of the untouched
        # kernel lists them as it always did (no counts at all reads as untouched, the old shape)
        cv = check_verdict(report, ctrl_mode, fold_input=any(cinfo.get(k) for k in _EDIT_COUNTS))
        return 200, {
            "ok": cv["ok"], "verdict": cv["verdict"],
            **{k: cv[k] for k in ("code", "error", "detail", "as_written", "fix", "note",
                                  "warnings", "input_findings", "input_own_accepted", "unverified")
               if k in cv},
            "stage": "done" if cv["ok"] else "check", "op": "check",
            "name": name,
            "function": cinfo.get("kernel", function), "base_sha256": base_sha,
            "ctrl_mode": ctrl_mode,
            "n_before": cinfo.get("n_before"), "n_after": cinfo.get("n_after"),
            "added": cinfo.get("added"), "changed": cinfo.get("changed"),
            "deleted": cinfo.get("deleted"), "ctrl_changed": cinfo.get("ctrl_changed"),
            **{k: cinfo[k] for k in ("spans_ignored", "pinned_rows_changed") if cinfo.get(k)},
            **_word_trial_offer(body, cinfo.get("force_words_available"), want_regcount),
            # a reorder changes no row's text, so changed alone said 0 where the apply says reordered_rows
            # (a function's check that refused before its apply finished has no counts at all)
            "reordered_rows": cinfo.get("reordered_rows") or (0 if "n_before" in cinfo else None),
            "check": report,
            **sched_reply(cinfo),
            **({"hunk_diff": hunk_diff} if hunk_diff is not None else {}),
            **({"vsass": vs_report} if vs_report else {}),
            "elapsed_ms": _ms(t0)}

    if sched_err:
        return 200, {"ok": False, "stage": "request", "code": "sched_mode", "name": name,
                     "function": function, "error": sched_err, "elapsed_ms": _ms(t0)}
    if exact_words:
        if want_regcount is not None:
            return request_refusal("force_words needs a fixed register count. Expand virtual registers first.")
        # Keep the same oracle proof as an ordinary patch, using the one check
        # on the final bytes. A refusal here precedes even the verdict write.
        guarded_sha = refusal_code = None

        def guard(sha, oracle_error):
            nonlocal guarded_sha, refusal_code
            held = _held_refusal(cfg, name, pj, sha)
            if held is not None:
                refusal_code = "sched_force_held"
                raise ValueError(held)
            if oracle_error:
                refusal_code = "force_words_oracle"
                raise ValueError("KernelScope cannot activate these bytes. You can save this draft as an "
                                 f"unverified cubin with KernelBox. {oracle_error}")
            guarded_sha = sha

        sched_opts = {"force_words": True, "force_guard": guard}
    # only an apply checks an import whose check is missing or due again, so its input is judged
    # as a native build's is; a dump, check or dry run reads the stored verdict and writes nothing
    from .import_ops import ensure_checked
    # decided before anything is written: an edit of an import whose check is not verified is
    # never recorded verified, not even for a moment
    import_answer = ensure_checked(cfg, name, base_path=base)     # the snapshot it applies to
    hold = _import_hold(import_answer)
    try:
        with stages.span("reconcile_sched"), _holding(sec, hold), _forcing(sec, body):
            # allow_hazard=False is check.gate's view; sched_force writes floor and scoreboard findings
            patched, info = sec.textedit_cubin(
                base, text, kernel=function, ctrl_mode=ctrl_mode,
                allow_hazard=_SCHED_FORCE if body.get("sched_force") is True else False, **sched_opts,
                **fn_kw, **(own_kw if import_answer is None else {}))
    except Exception as e:
        # keep the scheduler's words and expose the findings under a code
        out = {"ok": False, "stage": "apply", "name": name,
               "function": function, "error": f"{e}",
               **({"vsass": vs_report} if vs_report else {}),
               "elapsed_ms": _ms(t0)}
        if exact_words:
            if refusal_code:
                out["code"] = refusal_code
            if refusal_code == "force_words_oracle":
                import shlex
                # Instructions for the person saving the draft. The serve never runs kbox.
                out["trial_command"] = (
                    f"kbox sass text-edit base.cubin --kernel={shlex.quote(function)} "
                    "--from-file trial.hsass --force-words -o trial.cubin")
                out["hint"] = ("Save the draft as trial.hsass and the original cubin as base.cubin. "
                               "Then run the trial_command locally.")
                out["base_sha256"] = base_sha
            return 200, out
        if body.get("_function_symbol"):
            # the in-place edit of one function names the rule it could not prove (linked_edit), and the
            # whole-kernel check below would read the function's rows as the whole kernel
            code = getattr(e, "code", None)
            return 200, dict(out, **({"code": code} if isinstance(code, str) else {}))
        out.update(_word_trial_offer(body, getattr(e, "force_words_available", False), want_regcount))
        code = _apply_refusal_code(str(e), kind=getattr(e, "kind", None))
        if code is not None:
            out["code"] = code
            # the hazard gate would write these findings with sched_force (kerneltools sets it where the gate
            # judges them, and no other refusal has it); it does not promise the apply then succeeds
            out["forceable"] = getattr(e, "forceable", None) is True
            try:
                # the apply just refused: the check names its findings with no second apply
                cinfo = check_text(text, ctrl_mode=ctrl_mode, check_fill=False)
                cv = check_verdict(cinfo.get("check"), ctrl_mode)
                out["verdict"] = cv["verdict"]
                if cv.get("detail"):
                    out["detail"] = cv["detail"]
                elif cv["verdict"] == "unavailable":
                    out["detail"] = {"hazards": [], "check_error": cv["error"]}
                else:
                    out["detail"] = {
                        "hazards": [], "infeasibilities": [],
                        "note": "the check's gate refuses nothing in this text"
                                + (f" (as written it would: {cv['fix']})"
                                   if cv.get("as_written") else "")
                                + "; the refusal above names the dependency "
                                  "the scheduler could not place"}
            except Exception as ce:
                out["detail"] = {"hazards": [], "check_error": f"{ce}"}
            out["elapsed_ms"] = _ms(t0)
        return 200, out
    if want_regcount is not None:
        # both sh_info and EIATTR: the driver reads EIATTR, and a mismatch can trap
        try:
            # raise only, never below a count the concrete operands need
            have = sec.declared_regcount(patched, kernel=function)
            if not have or want_regcount > have:
                patched = sec.set_regcount_bytes(patched, want_regcount,
                                                 kernel=function)
        except Exception as e:
            return 200, {"ok": False, "stage": "regcount", "name": name,
                         "function": function,
                         "error": f"allocation needs regcount "
                                  f"{want_regcount} but patching it "
                                  f"failed: {type(e).__name__}: {e}",
                         "vsass": vs_report, "elapsed_ms": _ms(t0)}
    cubin_sha = sha256_bytes(patched)
    if exact_words and (guarded_sha != cubin_sha or info.get("force_words") is not True):
        return 200, {"ok": False, "stage": "oracle", "code": "force_words_unchecked", "name": name,
                     "function": function, "error": "the oracle did not check these exact words. Nothing activated."}
    if cubin_sha == base_sha and any(info.get(k) for k in _EDIT_COUNTS):
        # refused before anything is written or run: recording these bytes would make the base active
        # again under a reply that counts the text's changes
        return 200, {**_same_as_base_refusal(info, base_sha, eb.patch_id), "name": name,
                     "function": function, **({"vsass": vs_report} if vs_report else {}),
                     "elapsed_ms": _ms(t0)}

    # Dispatch the final bytes beside the oracle; a later refusal invalidates the run.
    run_thread = None
    run_box = {}
    if run_params is not None:
        pending_bytes = patched
        pending_params = dict(run_params)
        run_cancelled = threading.Event()

        def _dispatch_pending():
            try:
                # not remembered
                run_box["res"] = run_launch(
                    cfg, {"name": name, "function": function,
                          **pending_params, "remember": False},
                    context=GuardedLaunch(
                        pending=pending_bytes,
                        pending_cancelled=run_cancelled,
                        pending_patch={"kind": "sass-textedit",
                                       "based_on": eb.patch_id,
                                       "base_sha256": base_sha}))
            except Exception as e:     # includes concurrent.futures.CancelledError after the join timed out
                run_box["res"] = (200, {
                    "ok": False, "stage": "dispatch",
                    "error": f"{type(e).__name__}: {e}"})
        # The helper keeps the kernel's family.
        from .. import items, toolbox
        run_thread = threading.Thread(
            target=items.heads.carried(toolbox.carry(_dispatch_pending)),
                                      name="pending-apply-run", daemon=True)
        run_thread.start()

    # The apply and any pending run describe the same saved bytes.
    schedule_warning = {}

    def _with_run(code, payload):
        """Join the pending run: a clean apply labels its saved bytes, a later
        refusal invalidates it visibly."""
        if run_thread is None:
            return code, payload
        run_payload = join_pending_run(run_thread, _PENDING_RUN_JOIN_S, run_box, run_cancelled)
        clean = (code == 200 and payload.get("ok") is True
                 and payload.get("op") == "apply"
                 and "version_warning" not in payload)
        if clean:
            payload["run"] = label_pending_run(
                run_payload, payload.get("patch_id"),
                ran_sha=sha256_bytes(pending_bytes),
                saved_sha=saved_patch_sha(cfg, name, payload.get("patch_id")))
        else:
            if payload.get("ok") is True:
                stage, why = "version", payload.get("version_warning")
            else:
                stage, why = payload.get("stage"), payload.get("error")
            payload["run"] = {
                **run_payload, "invalidated": True,
                "invalidated_reason":
                    f"the apply was rejected after dispatch "
                    f"(stage {stage}): {why}"}
        if schedule_warning:
            # The run started before publication. Give it the saved patch's warning and verdict.
            run = payload["run"]
            run.update(schedule_warning)
            if "schedule_verdict" in run:
                after = payload.get("verdict")
                if isinstance(after, dict) and after.get("state"):
                    run["schedule_verdict"] = after
                else:
                    del run["schedule_verdict"]
        from .run import hoist_default_launch
        return code, hoist_default_launch(payload, run_payload)

    ed_dir, dir_err = _artifact_subdir(cfg.workdir, name, _TEXTEDIT_SUBDIR)
    if dir_err is not None:
        return _with_run(200, {"ok": False, "stage": "persist",
                               "error": dir_err})
    fname = f"{name}.{_symbol_part(function)}.textedit.cubin"
    dest = os.path.join(ed_dir, fname)
    # gated before writing: a rejection persists nothing
    forced_hazards = _forced_hazards(body, info)
    forced = exact_words or bool(forced_hazards)
    kind = "force_words" if exact_words else "allow_hazard"
    if forced_hazards:
        # bytes a saved state already holds would make no new record, and the forced write would mark
        # that state's bytes unverified for good, its record silent about why: nothing is written
        held = _held_refusal(cfg, name, pj, sha256_bytes(patched))
        if held is not None:
            return _with_run(200, {"ok": False, "stage": "apply", "code": "sched_force_held", "name": name,
                                   "function": function, "error": held, "elapsed_ms": _ms(t0)})
    with stages.span("oracle"):
        try:
            # an edit of an import whose check is final and unverified is marked, and so is a forced one:
            # either kind keeps the bytes unverified in the verdict store, as the CLI's --allow-hazard does
            kinds = ([_UNVERIFIED_IMPORT] if hold and hold[1] else []) + ([kind] if forced else [])
            if exact_words:
                # guard saw the oracle pass on cubin_sha. The standard writer
                # would also require a register budget that this trial disputes.
                with open(base, "rb") as f:
                    bad = sec.write_cubin(dest, patched, base=f.read(), kinds=kinds,
                                          inputs=[base_sha], tool="sass --force-words")
            else:
                bad = sec.gated_write(dest, patched, src=orig_base, judged=info.get("oracle_gate"),
                                      **({"kinds": kinds} if kinds else {}))
        except MemoryError:
            raise
        except Exception as e:
            return _with_run(200, {
                "ok": False, "stage": "oracle", "name": name,
                "function": function,
                "error": f"oracle gate could not run: {type(e).__name__}: {e}",
                "elapsed_ms": _ms(t0)})
    if bad:
        return _with_run(200, {"ok": False, "stage": "oracle", "name": name,
                               "function": function, "error": bad,
                               **_word_trial_offer(body, info.get("fixed_layout"), want_regcount),
                               "elapsed_ms": _ms(t0)})
    mark = None
    if forced:
        mark = _word_mark(info) if exact_words else _forced_mark(forced_hazards)
        schedule_warning["sched_forced"] = True
    lowerings = (info.get("sched") or {}).get("below_contract")
    if lowerings:
        from ..inline_sass.result import below_contract_marker
        mark = below_contract_marker(lowerings, base=mark)
    if mark:
        schedule_warning["unverified_schedule"] = mark

    _keep_import_why(sec, patched, hold)
    if forced:
        # Explain which override the caller used and keep the original reason
        # when the input is itself an unverified import.
        try:
            why = _WORDS_WHY if exact_words else _FORCED_WHY
            sec.record_why(bytes(patched), f"{hold[0]}; {why}" if hold and hold[1] else why,
                           kinds=kinds)
        except Exception:
            traceback.print_exc()
    from . import cubin_verdict, verdict_brief         # serve/__init__ imports this module first

    stored = cubin_verdict(patched) if forced else {}
    if forced and (stored.get("state") == "verified"
                   or kind not in ((stored.get("written") or {}).get("kinds") or ())):
        # The write itself has to name this override. Kinds carried from the
        # inputs alone cannot keep an older positive record from taking effect.
        return _with_run(200, {"ok": False, "stage": "oracle", "code": "sched_force_unrecorded", "name": name,
                               "function": function, "elapsed_ms": _ms(t0),
                               "error": "the verdict store did not record the forced bytes as unverified, so they "
                                        "could read verified; nothing activated"})

    summary = {key: info.get(key) for key in (
        "n_before", "n_after", "added", "changed", "deleted", "retargeted_branches")}
    # Keep the same account of requested and shipped controls in the reply and the patch.
    controls = {
        "ctrl_mode": info.get("ctrl_mode", "auto"),
        "pinned_rows": info.get("pinned_rows") or [],
        "spans_ignored": info.get("spans_ignored") or 0,
        **({"ctrl_changed": info["ctrl_changed"]} if "ctrl_changed" in info else {}),
        **({"pinned_rows_changed": info["pinned_rows_changed"]} if info.get("pinned_rows_changed") else {}),
    }
    # refuse a concurrent base swap; the gated output is still scratch
    try:
        cur_sha = _sha256_file(orig_base)
    except OSError:
        cur_sha = None
    if cur_sha != base_sha:
        return _with_run(200, {
            "ok": False, "stage": "stale", "name": name,
            "function": function, "base_sha256": base_sha,
            "error": "the artifact's base cubin changed while "
                     "this edit was being applied — nothing was "
                     "recorded; re-dump and retry",
            "elapsed_ms": _ms(t0)})
    try:
      with stages.span("history"):
        pj, history_rec = _record_prebuilt_patch(
            cfg, name, expect_generation=base_gen,
            # a patch base guards parent hash and ancestry, a compile base the live sha
            expect_base_sha=None if eb.patch_id else base_sha,
            expect_parent_sha=base_sha if eb.patch_id else None,
            expect_in_active_chain=eb.patch_id or None,
            expect_source_sha=cubin_sha, entry={
                "kind": "sass-textedit",
                "function": function,
                "addr": 0,
                "requested_sass": "<sass_textedit>",
                "canonical_sass": (
                    "whole-function SASS text edit: "
                    f"{summary['n_before']} -> {summary['n_after']} rows, "
                    f"+{summary['added']} ~{summary['changed']} "
                    f"-{summary['deleted']}"
                    # history must disclose rewritten rows the author did not type
                    + (f" [vsass rename rewrote "
                       f"{(vs_report or {}).get('renamed_row_count')} "
                       "existing rows]"
                       if (vs_report or {}).get("renamed_row_count")
                       else "")
                    # history lists and patch titles say it too, as an inline-SASS forced build's do
                    + (f", UNVERIFIED schedule ({mark['reason']})" if forced else "")),
                "original_sass": "",
                "control_preserved": False,
                "edit_summary": summary,
                "scheduling": info.get("scheduling"),
                "scheduled_rows": info.get("scheduled_rows"),
                "sched_tier": info.get("sched_tier"),
                **{k: v for k, v in controls.items() if v},
                # the preset that ran and where it came from, kept with the edit
                **sched_reply(info),
                "base_cubin_sha256": base_sha,
                "base_patch_id": eb.patch_id,
                **({"vsass": vs_report} if vs_report else {}),
                # the oracle gate above passed these bytes, so their pass goes on record with them
                "verification": "passed",
                # Keep the schedule warning with the patch as well as its frozen version.
                **schedule_warning,
            },
            cubin_rel=os.path.join(_TEXTEDIT_SUBDIR, fname),
            based_on=eb.patch_id)
    except Exception as exc:
        return _with_run(200, {
            "ok": False, "stage": "history", "name": name,
            "function": function,
            "error": "the cubin passed its oracle, but activation/immutable "
                     "history persistence failed — it was NOT activated "
                     f"({type(exc).__name__}: {exc})",
            "elapsed_ms": _ms(t0),
        })

    # An ordinary edit can reproduce a trial's complete cubin. Reusing
    # its patch also reuses its warning, even if no override was requested.
    if history_rec.get("reused") and history_rec.get("sched_forced"):
        schedule_warning = {k: history_rec.get(k) for k in ("sched_forced", "unverified_schedule")}
    immutable_dest = os.path.join(cfg.workdir, name, history_rec["cubin"])
    patch_alias = f"patch:{name}:p{history_rec['id']}"
    variant_alias = (
        f"variant:{name}:text:{_sanitize_name(function)}:{cubin_sha[:12]}")
    version = None
    version_warning = None
    try:
        from ..versions import alias_version_id
        from .edit import _snapshot_cubin_variant, reused_version
        if history_rec.get("reused"):
            # bytes this kernel already holds: the reply names their existing version, and no version is saved
            version, evidence = reused_version(cfg, name, history_rec)
            variant_alias = history_rec.get("version_alias") or patch_alias
        else:
            parent_id = alias_version_id(cfg.data_dir, f"current:{name}")
            version, evidence = _snapshot_cubin_variant(
                cfg, name, immutable_dest, label=f"{name} text edit {function}",
                alias=[patch_alias, variant_alias],
                lineage={
                    "kind": "sass-textedit", "parent_id": parent_id,
                    "function": function, "base_cubin_sha256": base_sha,
                    "base_patch_id": eb.patch_id,
                    # the version edit.py judges the rows against: the inline-SASS apply's, else the build's
                    "base_version_id": ((pj["patches"].get(str(eb.patch_id)) or {}).get("version_id")
                                        if eb.patch_id else None),
                    "edit_summary": {key: value for key, value in summary.items()
                                     if key != "retargeted_branches"},
                    **({"unverified_schedule": mark} if mark else {}),
                })
            fields = {"version_id": version.get("id"),
                      "version_alias": patch_alias,
                      "version_attribution": evidence}
            history_rec.update(fields)

            # stamp these fields under the lock; never republish this request's stale tree
            def _stamp(cur: dict):
                rec = (cur.get("patches") or {}).get(str(history_rec["id"]))
                if not isinstance(rec, dict):
                    return False
                rec.update(fields)
                return True
            _locked_patches_update(cfg.workdir, name, _stamp, cfg)
    except Exception as exc:
        evidence = None
        version_warning = (
            "immutable text-edit snapshot failed: "
            f"{type(exc).__name__}: {exc}")
    verdict = verdict_brief(patched, unverified_schedule=mark) if lowerings else verdict_brief(patched)
    return _with_run(200, {
        "ok": True, "stage": "done", "op": "apply", "name": name,
        "function": info["kernel"],
        **({"scope": info["scope"]} if info.get("scope") else {}),
        **summary,
        "n_before": info["n_before"], "n_after": info["n_after"],
        "scheduling": info.get("scheduling"),
        "scheduled_rows": info.get("scheduled_rows"),
        "sched_tier": info.get("sched_tier"),
        "ctrl_words_rewritten": info.get("ctrl_words_rewritten"),
        "reordered_rows": info.get("reordered_rows") or 0,
        **controls,
        **sched_reply(info),
        **({"sched_verify": owned_findings(info["sched_verify"],
                                           input_source(eb.kind, import_answer is not None))}
           if info.get("sched_verify") else {}),
        **({"force_words": True, "forced_rows": info["forced_rows"]} if exact_words else {}),
        **schedule_warning,
        **({"verified": False} if schedule_warning else {}),
        **({"hazard_warnings": [str(h) for h in info["hazards"]]}
           if info.get("hazards") else {}),
        **({"regcount_raised": info["regcount_raised"]}
           if info.get("regcount_raised") else {}),
        # a deleted row's control folded into its neighbours, and what a deleted row wrote that a
        # surviving row still reads
        **{k: info[k] for k in ("control_absorb", "defuse_warnings") if info.get(k)},
        # the aggressive preset's pairs, spaced tighter than NVIDIA does, per kernel (present only when non-empty)
        **({"sched_aggressive": info["sched_aggressive"]} if info.get("sched_aggressive") else {}),
        "base_sha256": base_sha,
        "base_patch_id": eb.patch_id,
        "cubin_sha256": cubin_sha,
        "verdict": _with_import_why(verdict, import_answer),
        "new_cubin_file": os.path.join(name, _TEXTEDIT_SUBDIR, fname),
        "active_cubin_file": os.path.join(name, history_rec["cubin"]),
        "patch_id": history_rec["id"],
        # the edit made bytes the kernel already held: version_id is their existing version, and none was saved
        **({"reused": True} if history_rec.get("reused") else {}),
        **({"vsass": vs_report} if vs_report else {}),
        **({"vsass_renamed_rows": vs_report["renamed_row_count"]}
           if (vs_report or {}).get("renamed_row_count") else {}),
        **_history_payload(pj),
        "version_id": version.get("id") if version else None,
        "version_alias": variant_alias if version else None,
        **({"version_attribution": evidence} if evidence else {}),
        **({"version_warning": version_warning} if version_warning else {}),
        **({"hunk_diff": hunk_diff} if hunk_diff is not None else {}),
        "elapsed_ms": _ms(t0),
    })
