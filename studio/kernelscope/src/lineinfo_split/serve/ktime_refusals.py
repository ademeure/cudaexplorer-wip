"""ktime refusals in the user's terms: rows by idx, pc and source line, the other capture path's
request, and the deployment and fill blockers ``ktime {check: true}`` lists."""
from __future__ import annotations

import copy
import functools
import os
import tempfile
from typing import Optional, Tuple

from .. import kbox_client, versions
from rsi_core import mcp as _mcp
from ..ktime.model import KtimeError
from .validate import _OpConfig, refuse


# SASS-capture refusals a source-level probe build answers: it recompiles, so no register home,
# schedule proof, jump table, call, exit block, smem budget or SASS editor's register-budget check
# of the original SASS applies
_PROBE_ANSWERS = ("ktime_no_budget", "ktime_ring_budget", "ktime_loop_immediate_budget",
                  "ktime_call_rel", "ktime_cfg_unresolved", "ktime_liveness_poisoned",
                  "ktime_sched_verify", "ktime_identity_gate", "ktime_exit_block",
                  "ktime_smem_budget", "ktime_param_append_unsupported",
                  "ktime_setmaxnreg_editor")
# Probe refusals the SASS capture answers; a failed run only when its detail says the recompiled
# kernel failed (``path_specific: "probe"``)
_SASS_ANSWERS = ("ktime_probe_source", "ktime_run_failed")

# measured on a B200
PATH_TRADEOFF = ("the SASS-level capture keeps its stamps in registers and stores once at the "
                 "end, the cheapest; the probe build pays a real store per firing (B200: x1.07 "
                 "on a long persistent loop kernel, x1.7-2.3 on microsecond kernels)")


def check_blocker(cls: str, code: str, severity: str, why: str, fix: str) -> dict:
    """One ktime {check: true} blocker record that names no rows."""
    return {"class": cls, "code": code, "severity": severity, "n_rows": 0, "rows": [],
            "why": why, "fix": fix}


# the causes of an unevaluated plan that a run may still get past: a python plan, which a run evaluates first,
# another op holding the plan's evaluation lock, an evaluation longer than the check gives it
# (plan_lookup.CHECK_EVAL_BUDGET_S), and a plan whose evaluation lock is unavailable, under which a run still evaluates
# and a check does not
_PLAN_CAUSES_UNKNOWN = ("python", "busy", "deadline", "no_lock")


def _plan_words(row: dict, name: str, function: str, imported: bool = False) -> Tuple[str, str, str]:
    """``(cause, why, fix)`` of one plan a ktime check left unevaluated (a ``plan_pending`` row). An imported kernel
    has no stored or default launch to run instead, so its fix never offers ``"plan": false``."""
    from .plan_names import PLAN_FALSE_FIX
    # the plan's own plan_eval body, which names a named or project plan and a shape point (plan_lookup)
    body = row.get("plan_eval") or {"name": name, "function": function}
    evaluate = "plan_eval {" + ", ".join(f"{k}: {v!r}" for k, v in body.items()) + "}"
    # a row with no cause is a python plan, the one plan a check leaves pending without trying it
    # (plan_lookup.evaluates)
    cause = row.get("cause") or "python"
    stale = (f"the launch plan of {row.get('label')} ({row.get('format')}) has no usable evaluation "
             f"({row.get('why')})")
    fixes = [f for f in row.get("fixes") or () if not (imported and f == PLAN_FALSE_FIX)]
    if cause == "python":
        why = f"{stale}, and it is a python plan, which a check never runs, because a check runs no person's code"
        fix = f"{evaluate} evaluates it (or a real ktime, which evaluates it first), then check again"
    elif cause in ("busy", "deadline"):
        # each detail is a sentence about this check: it waited for another op, or ran out of its time
        why = f"{stale}, and {row.get('detail')}"
        fix = "; or ".join(fixes)
    else:
        failed = "evaluating it failed" if row.get("eval_stage") else "it cannot be evaluated here"
        why = f"{stale}, and {failed} ({row.get('detail')})"
        if row.get("eval_stage") == "subject":
            # the signature read takes the kernel's stored launch record whatever the request's stored_launch
            # says, under the subject's canonical spelling (plan_files.subject_of), which this row does not name
            fix = (f"{evaluate} shows why the kernel's signature could not be read; when its stored launch "
                   "record is the cause (an 'args' index out of range, say), launch_spec with clear: true for "
                   "that kernel and function drops the record; then check again")
        else:
            fix = "; or ".join(fixes) + "; then check again"
    return cause, why, fix


def plan_blockers(res, name: str, function: str) -> list:
    """A ktime check's ``plan_unevaluated`` blocker for each plan it left unevaluated (plan_lookup.EVALUATE_TOML),
    naming its ``cause`` and, in ``stale``, why the last evaluation cannot be used."""
    from .plan_names import PLAN_UNEVALUATED
    out = []
    for row in getattr(res, "plan_pending", None) or ():
        cause, why, fix = _plan_words(row, name, function)
        severity = "unknown" if cause in _PLAN_CAUSES_UNKNOWN else "refuses"
        out.append(dict(check_blocker("dispatch", PLAN_UNEVALUATED, severity,
                                      why + "; the arguments checked are the signature's, since the plan's are "
                                      "known only once it is evaluated",
                                      fix),
                        cause=cause, stale=list(row.get("reasons") or ())))
    return out


def imported_plan_refusal(res, name: str, function: str):
    """The 409 of a ktime check of an imported kernel whose plan it left unevaluated. Such a kernel's only arguments
    are its plan's captured parameter buffer, so the check stops at the plan and says why it is unevaluated and what
    to do, in its blocker's words; ``imported_needs_launch`` would ask for a capture the kernel may already have."""
    from .plan_names import PLAN_UNEVALUATED
    row = res.plan_pending[0]
    cause, why, fix = _plan_words(row, name, function, imported=True)
    return refuse(409, "plan", PLAN_UNEVALUATED,
                  f"{why}; {name!r} is an imported kernel, whose only arguments are its plan's captured parameter "
                  "buffer, so this check cannot go on without that plan's evaluation",
                  hint="Fix: " + fix, cause=cause,
                  plan={"label": row.get("label"), "format": row.get("format"),
                        "stale": list(row.get("reasons") or ())})


def plan_evaluated_note(res) -> Optional[str]:
    """What a ktime check's reply says (``plan_evaluated_note``) when it evaluated the saved plan first, or used the
    evaluation another op made while it waited, with how long that took. A plan whose resolved plan names no
    inputs file (``inputs`` 0) gets none written."""
    words = []
    for row in getattr(res, "plan_evaluated", None) or ():
        plan = f"the saved plan {row.get('label')} ({row.get('format')})"
        took = f"{(row.get('elapsed_ms') or 0) / 1000:.1f} s"
        # a plan and its shape point evaluated together wrote two resolved plans (plan_lookup._evaluate_point)
        plans, inputs = row.get("plans", 1), int(row.get("inputs") or 0)
        files = ("resolved plan" + "s" * (plans > 1)
                 + (" and inputs file" + "s" * (inputs > 1) if inputs else ""))
        if row.get("by"):
            words.append(f"Another op evaluated {plan} while this check waited for it ({took}), because "
                         f"{row.get('why')}, and the check used that evaluation.")
        else:
            words.append(f"This check evaluated {plan} first, as a run would, because {row.get('why')}; that took "
                         f"{took} and wrote the {files} that a run now uses.")
    return " ".join(words) or None


def _artifact_json(cfg: _OpConfig, name: str):
    return versions.read_artifact(cfg.data_dir, name)


def _source_exists(cfg: _OpConfig, name: str) -> bool:
    from .patches import _find_source
    try:
        return _find_source(cfg, name) is not None
    except Exception:
        return False


def probe_hint(cfg: _OpConfig, name: str, body: dict, err) -> Optional[str]:
    """The probe-mode request that answers a SASS-capture refusal of a source-built artifact; None
    where probe mode is known not to serve the request (preflight.probe_known, which the op
    sets), and None for any saved state (version_id), whose frozen build probe mode cannot time
    (ktime_ops._look_refusal), whatever the op knows. Where the op's check passed on a
    source that keeps __sass__ blocks, whose probe build goes through inline SASS, it names the
    need no record shows before that build (preflight.PROBE_BLOCKS_NEED)."""
    from ..ktime import preflight as _kpre
    if body.get("capture_mode") == "probe" or getattr(err, "code", None) not in _PROBE_ANSWERS \
            or body.get("version_id") is not None or _kpre.is_probe_ruled_out():
        return None
    try:
        art = _artifact_json(cfg, name)
    except (OSError, ValueError):
        return None
    marks = (art.get("source_marks") if isinstance(art, dict) else None) or []
    if not marks and not _source_exists(cfg, name):
        return None                         # no source behind it: nothing to recompile
    state = _kpre.probe_capability()
    if state[0] != _kpre.PROBE_YES:
        # never advise a capture this deployment cannot run
        return (_kpre.probe_note(state) + "; the SASS-level capture is what runs here "
                "(ktime {check: true} lists every blocker of it at once)")
    swap = ("same request, plus capture_mode, without the SASS-level planning keys "
            "(quick, points, loops, homes, warps...)")
    tail = (f"it is a perturbed build, labelled as one, with the overhead measured against "
            f"the original cubin; {PATH_TRADEOFF} (help loop)")
    if _kpre.probe_keeps_blocks():
        tail = f"probe {_kpre.PROBE_BLOCKS_NEED}; " + tail
    if not marks:
        return ("capture_mode: \"probe\" works where the SASS rewrite cannot: add "
                f"__mark__(\"name\") statements to the kernel or a __device__ function it calls "
                f"(propose_version) and send "
                f"it ({swap}); " + tail)
    return (f"the source has {len(marks)} __mark__ call(s): capture_mode: \"probe\" ({swap}) "
            f"recompiles it with a real event store per mark, so every firing is recorded and "
            f"no register home is needed; {tail}")


def sass_hint(body: dict, err) -> Optional[str]:
    """The SASS-level request that answers a probe-capture refusal, or None."""
    code = getattr(err, "code", None)
    if body.get("capture_mode") != "probe" or code not in _SASS_ANSWERS:
        return None
    if code != "ktime_probe_source":
        detail = getattr(err, "detail", None)
        if not (isinstance(detail, dict) and detail.get("path_specific") == "probe"):
            return None
    return ("the SASS-level capture answers it where it fits: omit capture_mode (or send "
            "\"detailed\") and the probe key, with points by source line or __mark__ (help "
            f"loop); it instruments the original SASS, no recompile; {PATH_TRADEOFF}")


def _function_idx(cubin_bytes: bytes, symbol: str) -> dict:
    """``{pc: idx}`` of the function's rows: the instruction index sass_deps and sass_provenance take."""
    from ..ktime import plan as _kplan
    with tempfile.TemporaryDirectory(prefix="ktime-rows-") as d:
        path = os.path.join(d, "base.cubin")
        with open(path, "wb") as fh:
            fh.write(cubin_bytes)
        rows = _kplan.function_rows(path, symbol)
    return {int(a): i for i, a in enumerate(rows.addrs)}


def refusal_rows(words: str, detail, cubin_bytes: bytes, symbol: str, line_of=None):
    """A ktime refusal's ``(error, detail)`` with every named row given its idx, pc and source line.

    A scheduler refusal is reworded from its records, any other gains one line, and the probe
    pointer is made true for this deployment; any failure keeps the engine's words. ``line_of``
    maps to the user's own lines, so a run's refusal and ktime {check: true} name the same line; the
    structural blockers' lines (``detail.blockers``) are mapped the same way.
    """
    words, detail = _refusal_rows(words, detail, cubin_bytes, symbol, line_of)
    words, detail = _jump_tables(words, detail, cubin_bytes, symbol, line_of)
    mapped = _blocker_lines(detail, cubin_bytes, symbol, line_of)
    return _blocker_words(words, detail, mapped), mapped


# What a scheduler refusal says when its CFG engine gave up at a jump table
_CFG_FELL_BACK = ("the CFG engine fell back", "transfer-unresolved")
_JUMP_ROOTS = ("BRX", "BRXU", "JMX", "JMXU")
# the most jump tables named, as ktime {check: true} names at most ROWS_NAMED rows a blocker
_JUMP_TABLES_NAMED = 24


def _jump_tables(words: str, detail, cubin_bytes: bytes, symbol: str, line_of=None):
    """A scheduler refusal whose CFG engine fell back (ktime_sched_verify's 'transfer-unresolved
    at row N `BRX ...`') names the kernel's own jump tables in ``detail.jump_tables``, each with
    its idx, pc and C++ file and line from the line table, and one line of words. The engine's
    row N counts the instrumented shard's rows, so the kernel's tables are named instead. Any
    failure keeps the refusal as it was."""
    if not isinstance(words, str) or not any(k in words for k in _CFG_FELL_BACK):
        return words, detail
    from ..ktime import plan as _kplan
    from ..ktime import refusal_text as _rt
    from ..ktime import where as _kwhere
    try:
        with tempfile.TemporaryDirectory(prefix="ktime-rows-") as d:
            path = os.path.join(d, "base.cubin")
            with open(path, "wb") as fh:
                fh.write(cubin_bytes)
            rows = _kplan.function_rows(path, symbol)
        table = [(i, int(a), " ".join(str(t).split()).rstrip(";"))
                 for i, (a, t) in enumerate(zip(rows.addrs, rows.texts))
                 if _root_of(t) in _JUMP_ROOTS]
        if not table:
            return words, detail
        raw = _source_map(cubin_bytes, symbol, [a for _i, a, _t in table[:_JUMP_TABLES_NAMED]],
                          line_of)
        shown = _user_where(raw, line_of)
        recs = []
        for idx, pc, text in table[:_JUMP_TABLES_NAMED]:
            rec = {"idx": idx, "pc": f"0x{pc:x}", "text": text}
            if shown.get(pc) is not None:
                rec["source"] = _kwhere.words(shown[pc])
            site = _kwhere.user_site(raw.get(pc), line_of)
            if site is not None:
                # a line the user's files do not place is the split copy's, never "line"
                rec["file"] = site.file
                if site.line is not None:
                    rec["line"] = site.line
                elif site.table_line is not None:
                    rec["split_line"] = site.table_line
                if getattr(site, "inlined_from", None):
                    rec["inlined_from"] = site.inlined_from
            recs.append(rec)
    except Exception:                                   # noqa: BLE001
        return words, detail
    out = dict(detail) if isinstance(detail, dict) else {}
    out["jump_tables"] = recs
    if len(table) > len(recs):
        out["jump_tables_more"] = len(table) - len(recs)
    line = ("The kernel's jump tables (BRX), where the CFG engine gives up: "
            + "; ".join(f"idx {r['idx']} = pc {r['pc']}"
                        + (f", {r['source']}" if r.get("source") else "") for r in recs))
    return words + "\n" + _rt.cap_text(line, 480), out


def _root_of(text) -> str:
    """A SASS row's opcode root, past any predicate guard (``@P0 BRX R2 ...`` -> BRX)."""
    parts = str(text).split()
    if parts and parts[0].startswith("@"):
        parts = parts[1:]
    return parts[0].split(".")[0] if parts else ""


def _blocker_words(words: str, before, after) -> str:
    """The engine's "(line-table line N)" for a blocker the serve mapped, as the author's line."""
    if not isinstance(words, str) or before is after:
        return words
    pairs = zip(before.get("blockers") or [], after.get("blockers") or [])
    for b, a in pairs:
        if not (isinstance(b, dict) and isinstance(a, dict)) or "line" not in a \
                or b.get("line") is None or a["line"] == b["line"]:
            continue
        head = f"{b.get('ref')} {b.get('text')!r}"
        words = words.replace(f"{head} (line-table line {b['line']})", f"{head} (line {a['line']})")
    if isinstance(before.get("line"), int) and isinstance(after.get("line"), int):
        words = words.replace(f"from line-table line {before['line']})",
                              f"from line {after['line']})")
    return words


def _blocker_lines(detail, cubin_bytes: bytes, symbol: str, line_of):
    """``detail.blockers[]`` at the author's lines: each record's ``line`` and ``where`` /
    ``where_words`` (the split twin's line table) mapped through ``line_of``. A line it cannot
    place moves to ``split_line`` and its words say so, as for a capture's producer lines."""
    if not isinstance(detail, dict):
        return detail
    blockers = detail.get("blockers")
    blockers = [b for b in blockers if isinstance(b, dict)] if isinstance(blockers, list) else []
    top = detail.get("line") is not None and isinstance(detail.get("row"), int) \
        and not isinstance(detail.get("row"), bool)
    if not top and not any("line" in b or "where" in b for b in blockers):
        return detail
    from ..ktime import where as _kwhere
    out = dict(detail)
    if top:
        # a one-row refusal (the CALL's) names its row by index and its line-table line
        try:
            pc = {i: a for a, i in _function_idx(cubin_bytes, symbol).items()}.get(detail["row"])
        except Exception:                               # noqa: BLE001
            pc = None
        holder = {"pc": pc, "line": detail["line"]}
        holder = _blocker_lines({"blockers": [holder]}, cubin_bytes, symbol, line_of)["blockers"][0]
        out.pop("line")
        out.update({k: v for k, v in holder.items() if k in ("line", "split_line")})
        if not blockers:
            return out
    blockers = detail.get("blockers")
    pcs = {_pc_int(b.get("pc")) for b in blockers if isinstance(b, dict)} - {None}
    where_of: dict = {}
    if line_of is not None and pcs:
        try:
            where_of = _source_map(cubin_bytes, symbol, pcs, line_of)
        except Exception:                               # noqa: BLE001
            where_of = {}
    out["blockers"] = []
    for b in blockers:
        if not isinstance(b, dict):
            out["blockers"].append(b)
            continue
        b = dict(b)
        w = where_of.get(_pc_int(b.get("pc")))
        shown, unmapped = (_kwhere.at_user_lines(w, line_of) if w is not None else (None, True))
        if shown is not None and not unmapped and shown.line is not None:
            if "line" in b:
                b["line"] = shown.line
        elif "line" in b:
            b["split_line"] = b.pop("line")
        if "where" in b:
            if shown is not None and not unmapped:
                b["where"], b["where_words"] = shown.record(), _kwhere.words(shown)
            else:
                # the line table's frame, labelled: never under the author's `line`
                rec = dict(b["where"]) if isinstance(b["where"], dict) else {}
                if "line" in rec:
                    rec["split_line"] = rec.pop("line")
                b["where"] = rec
                if b.get("where_words"):
                    b["where_words"] = str(b["where_words"]) + _kwhere.LINE_TABLE_LABEL
        out["blockers"].append(b)
    return out


def _refusal_rows(words: str, detail, cubin_bytes: bytes, symbol: str, line_of=None):
    from ..ktime import preflight as _kpre
    from ..ktime import refusal_text as _rt
    words = _kpre.probe_words(words)
    if isinstance(detail, dict) and not detail.get("blocking") \
            and isinstance(detail.get("rows"), list) and detail["rows"] \
            and all(isinstance(r, int) and not isinstance(r, bool) for r in detail["rows"]):
        # a planner refusal names the original function's rows by index
        return _rows_where(words, detail, cubin_bytes, symbol, line_of)
    if not isinstance(detail, dict) or not detail.get("blocking"):
        return words, detail
    pcs = _rt.blocking_pcs(detail)
    if not pcs:
        return words, detail
    try:
        idx_of = _function_idx(cubin_bytes, symbol)
        where_of = _user_where(_source_map(cubin_bytes, symbol, pcs, line_of), line_of)
        out = copy.deepcopy(detail)
        if not _rt.annotate_rows(out, idx_of, where_of):
            return words, detail
    except Exception:                                   # noqa: BLE001
        return words, detail
    # reworded only when the engine's message is the step's: one another layer extended keeps it
    same = "step" in detail and (_kpre.probe_words(
        _rt.step_refusal_words(detail) or "") == words)
    rebuilt = _rt.step_refusal_words(out) if same else None
    if rebuilt:
        return _kpre.probe_words(rebuilt), out
    line = _rt.kernel_rows_line(out)
    return (words + ("\n" + line if line else "")), out


def _source_map(cubin_bytes: bytes, symbol: str, pcs, line_of) -> dict:
    """``where.source_map`` with the resolver's ``file_key``, so an imported artifact's rows
    name its files by display path everywhere, as its producer lines do."""
    from ..ktime import where as _kwhere
    path_key = getattr(line_of, "file_key", None)
    return _kwhere.source_map(cubin_bytes, symbol, pcs,
                              **({"file_key": path_key} if path_key else {}))


def _user_where(where_of: dict, line_of) -> dict:
    """``{pc: Where}`` at the user's own lines; a row with none keeps the split source's, and says so."""
    if line_of is None:
        return where_of
    from ..ktime import where as _kwhere
    return {pc: _kwhere.at_user_lines(w, line_of)[0] for pc, w in where_of.items()}


def _rows_where(words: str, detail: dict, cubin_bytes: bytes, symbol: str, line_of=None):
    """``detail.rows`` (original row indexes) as ``detail.rows_where``, plus one line on the message."""
    try:
        from ..ktime import where as _kwhere
        pc_of = {i: a for a, i in _function_idx(cubin_bytes, symbol).items()}
        rows = [r for r in detail["rows"] if r in pc_of]
        where_of = _user_where(
            _source_map(cubin_bytes, symbol, [pc_of[r] for r in rows], line_of), line_of)
    except Exception:                                   # noqa: BLE001
        return words, detail
    out = dict(detail)
    recs = []
    for r in rows:
        w = where_of.get(pc_of[r])
        recs.append({"idx": r, "pc": f"0x{pc_of[r]:x}",
                     **({"source": _kwhere.words(w)} if w is not None else {})})
    if not recs:
        return words, detail
    out["rows_where"] = recs
    line = "Rows by idx (as sass_deps and sass_provenance take them): " + "; ".join(
        f"idx {x['idx']} = pc {x['pc']}" + (f", {x['source']}" if x.get("source") else "")
        for x in recs[:8]) + (f"; +{len(recs) - 8} more (detail.rows_where)"
                              if len(recs) > 8 else "")
    return words + "\n" + line, out


def _deployment_blockers(gpu_type, cubin_path, launch_from) -> list:
    """What a real run asks of the deployment after planning, as check records.

    ``refuses`` where the local answer is a refusal, ``unknown`` where it cannot be known here.
    Without these the check said ok for an sm_100a cubin checked against an L4.
    """
    from ..launch.gpu import (name_the_pin as _name_the_pin, preflight_refusal as _preflight_refusal,
                              where_block as _where_block)
    rec = functools.partial(check_blocker, "deployment")
    out = []
    try:
        off = _mcp.offline_reason()
        ok, cfg_why = _mcp.configured()
    except Exception as e:                              # noqa: BLE001
        off, ok, cfg_why = None, False, f"{type(e).__name__}: {e}"
    if off is not None:
        out.append(rec("mcp_config", "unknown",
                       "the KernelBox boundary is offline in this process, so whether "
                       "a run can dispatch here is unknown",
                       "check on the serve that runs ktime, or with the boundary online"))
    elif not ok:
        words, hint = kbox_client.unconfigured_words(cfg_why)
        out.append(rec("mcp_config", "refuses",
                       "ktime runs on a GPU through the KernelBox MCP boundary, which "
                       f"is not configured: {words}", hint or "configure the boundary"))
    try:
        why = kbox_client.gpu_type_refusal(gpu_type)
    except Exception:                                   # noqa: BLE001
        why = None
    if why is not None:
        out.append(rec("gpu_type_not_selectable", "refuses", why,
                       "pick a GPU type this boundary runs (gpu_type)"))
    try:
        pre = _name_the_pin(_preflight_refusal(gpu_type, cubin_path), launch_from)
        where = _where_block(gpu_type, cubin_path) if pre is None else {}
    except Exception:                                   # noqa: BLE001
        pre, where = None, {}
    if pre is not None:
        out.append(rec("cubin_arch_mismatch", "refuses", str(pre.get("error") or ""),
                       str(pre.get("hint") or "rebuild for the GPU, or pick a GPU "
                                                "that loads this cubin")))
    elif where.get("accepts") is None:
        out.append(rec("cubin_arch_unknown", "unknown",
                       f"no GPU catalog answer here ({where.get('catalog') or 'uncached'}): "
                       f"whether {gpu_type or 'the GPU'} loads this cubin is unknown",
                       "a status call fills the catalog; the dispatch decides"))
    return out


def _fill_blockers(cfg: _OpConfig, effective, gpu_type) -> list:
    """The measured-map fills the deployment cannot produce, as check records."""
    return (_sm_side_blockers(cfg, effective, gpu_type)
            + _supplemental_blockers(cfg, effective, gpu_type))


def _supplemental_blockers(cfg: _OpConfig, effective, gpu_type) -> list:
    """An ``sm_supplemental`` fill: nothing when a run would ship a cached one (the run's own
    rule, smside_ops.cached_maps), refuses when the boundary does not offer it, else unknown (it
    needs the locality registers)."""
    from ..plan_eval import SM_SUPPLEMENTAL_FILL
    from . import smside_ops
    if not any(isinstance(e, dict) and e.get("pattern") == SM_SUPPLEMENTAL_FILL
               for e in (effective or [])):
        return []
    data_dir = getattr(cfg, "data_dir", None) or "."
    try:
        caps = kbox_client.capabilities()
    except Exception:                                   # noqa: BLE001
        caps = {}
    if smside_ops.cached_maps(data_dir, gpu_type, caps, supplemental=True) is not None:
        return []
    rec = functools.partial(check_blocker, "fill")
    fix = ("take the sm_supplemental input out of the plan, or run on a GPU whose status "
           "locality.gpus[i].locality_sreg is true")
    if isinstance(caps, dict) and caps and not caps.get("run_cubin_sm_supplemental"):
        return [rec("sm_supplemental_unavailable", "refuses",
                    "this KernelBox server does not offer the sm_supplemental fill "
                    "(run_cubin_sm_supplemental)", "redeploy it, or " + fix)]
    return [rec("sm_supplemental_unknown", "unknown",
                "an sm_supplemental fill is read from %locality_domain_supplemental_sm, which "
                "reads true values only on driver API 13050 (CUDA 13.5) or later, and it has no "
                f"latency fallback; this serve holds no such map for {gpu_type or 'this GPU type'} "
                "that a run would ship, so whether this deployment reads it is unknown until a "
                "run does",
                fix)]


def _sm_side_blockers(cfg: _OpConfig, effective, gpu_type) -> list:
    """An ``sm_side`` fill the deployment cannot produce, as check records.

    KernelBox measures the fill at run time on the GPU's two locality domains; the check names
    what the run will meet from what the run itself checks: a cached map (nothing), a boundary
    that says it cannot measure the map (refuses), the last probe's refusal (may_refuse), else
    unknown.
    """
    from ..launch.inputs import sm_side_in_effective
    from . import smside_ops
    if not sm_side_in_effective(effective):
        return []
    rec = functools.partial(check_blocker, "fill")
    fix = ("take the sm_side input out of the plan, or run on a B200 or B300 whose KernelBox "
           "driver has the CUDA 13.4 locality API (branch 615 or later)")
    data_dir = getattr(cfg, "data_dir", None) or "."
    try:
        caps = kbox_client.capabilities()
    except Exception:                                   # noqa: BLE001
        caps = {}
    if smside_ops.cached_maps(data_dir, gpu_type, caps) is not None:
        return []
    # The boundary's own answer first, so a certain refusal is never hidden by a remembered one.
    # A capability list without the key is an older server whose worker the run itself asks.
    if isinstance(caps, dict) and "run_cubin_sm_side" in caps and not caps["run_cubin_sm_side"]:
        return [rec("sm_side_unavailable", "refuses",
                    "an sm_side fill is measured by KernelBox on the GPU's two locality "
                    "domains, and this KernelBox says it cannot (run_cubin_sm_side is false)",
                    fix)]
    last = smside_ops.read_refusal(data_dir, gpu_type)
    if last is not None:
        return [rec("sm_side_unavailable", "may_refuse",
                    f"the last sm_side probe on {gpu_type or 'this GPU type'} here refused "
                    f"({last.get('at')}): {last['why']}",
                    fix + "; a run probes again, and its success clears this")]
    return [rec("sm_side_unknown", "unknown",
                "an sm_side fill is measured by KernelBox at run time on the GPU's two "
                "locality domains, which needs a B200 or B300 and a driver with the CUDA "
                f"13.4 API; this serve holds no map for {gpu_type or 'this GPU type'} that a run would "
                "ship, and no "
                "probe here has refused, so whether this deployment produces it is "
                "unknown until a run probes it", fix)]


def _arg_blocker(refusal: Tuple[int, dict]) -> dict:
    payload = refusal[1]
    return check_blocker("dispatch", payload.get("code") or "bad_request", "refuses",
                         str(payload.get("error") or ""),
                         str(payload.get("hint") or "the message names the fix"))


# A capture's stamp that its producer ``line`` / ``producer_line`` keys hold the author's lines.
PRODUCER_LINES_KEY, PRODUCER_LINES_AUTHOR = "producer_lines_from", "author"


def _pc_int(pc) -> Optional[int]:
    """A record's pc as an int: the report writes ``"0x1a0"`` (facts.origin), older callers an int."""
    if isinstance(pc, bool):
        return None
    if isinstance(pc, int):
        return pc
    if isinstance(pc, str):
        try:
            return int(pc, 16)
        except ValueError:
            return None
    return None


def user_producer_lines(doc: dict, cubin_bytes: bytes, symbol: str, line_of,
                        stamp: bool = True) -> None:
    """Every producer line of a capture at the author's own line: each point producer's ``line``
    and the summary's ``top_waits[].producer_line`` (a serve capture runs the split twin, whose
    line table numbers the split copy). A line it cannot place for any reason (no resolver, no
    line table, a row the map does not cover) moves to ``split_line`` (``producer_split_line``),
    so the author's key never holds a split-copy line. In place; ``stamp`` writes
    ``producer_lines_from``, so a stored document read back later is known to hold author lines
    (``ktime_docs.normalize_doc``, which relabels an unstamped one without stamping it).

    A placed line names its file beside it (``file``, ``producer_file``). A row inlined from a
    CUDA header takes its call site's line in the user's file, and ``inlined_from``
    (``producer_inlined_from``) keeps the header's ``{file, line}``, also when the call site
    cannot be placed; with no call site in a file of the user's, the header's own line stays
    and its file is the header (else ``__shfl_down_sync``'s rows would name line 439 of the
    header as a line of the user's file)."""
    if stamp:
        doc[PRODUCER_LINES_KEY] = PRODUCER_LINES_AUTHOR
    point_keys = ("line", "split_line", "file", "inlined_from")
    top_keys = ("producer_line", "producer_split_line", "producer_file", "producer_inlined_from")
    recs = [(pr, point_keys, pr.get("pc"))
            for pt in doc.get("points") or () if isinstance(pt, dict)
            for pr in pt.get("producers") or () if isinstance(pr, dict)]
    recs += [(t, top_keys, t.get("producer_pc"))
             for t in (doc.get("summary") or {}).get("top_waits") or () if isinstance(t, dict)]
    recs = [(rec, keys, _pc_int(pc)) for rec, keys, pc in recs if rec.get(keys[0]) is not None]
    if not recs:
        return
    from ..ktime import where as _kwhere
    where_of: dict = {}
    if line_of is not None:
        try:
            where_of = _source_map(cubin_bytes, symbol,
                                   {pc for *_r, pc in recs if pc is not None}, line_of)
        except Exception:                               # noqa: BLE001
            where_of = {}
    for rec, (key, split_key, file_key, inlined_key), pc in recs:
        w = where_of.get(pc) if pc is not None else None
        site = _kwhere.user_site(w, line_of) if w is not None else None
        if site is not None and site.inlined_from:
            # the header the row came from, known whether or not its call site is placed
            rec[inlined_key] = dict(site.inlined_from)
        if site is None or site.unmapped:
            line = rec.pop(key)
            # a call site's line-table line is the split copy's, the header's line is not
            rec[split_key] = site.table_line if site is not None and site.inlined_from else line
            continue
        rec[key] = site.line
        if site.file:
            rec[file_key] = site.file


# The ktime request seam that asks a hang capture for its points' lines (hang_lines): a run's
# hang_snapshot sends it, and a plain ktime pays no line-table pass for lines no view reads.
HANG_LINES_KEY = "_hang_lines"


def hang_lines(doc: dict, cubin_bytes: bytes, symbol: str, line_of) -> None:
    """A hang capture's points at the author's own lines, in place: ``hang.lines`` maps each
    point's pc (``"0x1a0"``) to ``k.cu:14``, which a run's hang_snapshot names beside each warp's
    last stamp and wait (serve/hang_snapshot.py). The lines are a courtesy: a pc the resolver
    cannot place on the author's file is left out, and so is every pc after any failure."""
    hs = doc.get("hang")
    if not isinstance(hs, dict) or line_of is None:
        return
    try:
        from ..ktime import where as _kwhere
        pcs = {pt["pc"]: _pc_int(pt["pc"]) for pt in doc.get("points") or ()
               if isinstance(pt, dict) and isinstance(pt.get("pc"), str)}
        where_of = _source_map(cubin_bytes, symbol,
                               {pc for pc in pcs.values() if pc is not None}, line_of)
        lines = {}
        for text, pc in pcs.items():
            site = _kwhere.user_site(where_of.get(pc), line_of)
            if site is not None and not site.unmapped:
                lines[text] = f"{site.file}:{site.line}" if site.file else f"line {site.line}"
        if lines:
            hs["lines"] = lines
    except Exception:                                   # noqa: BLE001
        return


def _user_lines(cfg: _OpConfig, name: str, symbol: str, look=None):
    """``(file, line) -> the user's own line`` from the artifact's source map, or None if unreadable.

    A measure of a saved state (``look``) reads that state's frozen artifact, never the working
    copy's: after a source edit the two map one cubin line to different lines.
    """
    try:
        art = look.art if look is not None else _artifact_json(cfg, name)
        return user_line_resolver(art, symbol)
    except Exception:                                   # noqa: BLE001
        return None


def user_line_resolver(art: dict, symbol: str):
    """``provenance.line_resolver`` over one artifact. An imported artifact's resolver also
    carries ``file_key``, the line-table path to display path map its rows were named with
    (``import_artifact.display_key_for``), because it matches exact display paths such as
    ``src/k.cu`` and a basename (``k.cu``) never joins one."""
    from .. import import_artifact, provenance
    resolver = provenance.line_resolver(art, symbol)
    if import_artifact.is_import(art):
        try:
            resolver.file_key = import_artifact.display_key_for(art)
        except Exception:                               # noqa: BLE001
            pass    # a malformed import's path maps: basenames, as before, rather than no lines
    return resolver


def readback_at_plan(args_spec, arch: str, gpu_state, readback_bytes):
    """The after-plan check, before any shard is built: the one count over the plan's own clock
    buffers (``check.at_plan_refusal``, the runner's layout).

    Outputs and records that fit apart but not together refuse now, not after the builds, and
    the refusal names both shares and which one is over.
    """
    from ..ktime import check as _kcheck

    def at_plan(plan):
        try:
            return _kcheck.at_plan_refusal(args_spec, plan, arch=arch, gpu_state=gpu_state,
                                           readback_bytes=readback_bytes)
        except KtimeError as e:
            return e if e.code == "ktime_no_budget" else None
    return at_plan


def readback_shares_of(args_spec, arch: str, gpu_state, readback_bytes, *,
                       plan=None, build=None, raised: bool = False) -> dict:
    """``plan_summary.readback``: the read-back budget's two shares, or
    ``{"unknown": why}`` when they cannot be counted (never a reason to lose the reply).
    ``raised``: the request named no budget and ``readback_bytes`` is direct capture's own
    (``check.direct_budget``), so ``from`` says that and not that the request named it."""
    from ..ktime import check as _kcheck
    try:
        if build is not None:
            shares = _kcheck.build_shares(args_spec, build, arch=arch, gpu_state=gpu_state,
                                          readback_bytes=readback_bytes)
        else:
            shares = _kcheck.plan_shares(args_spec, plan, arch=arch, gpu_state=gpu_state,
                                         readback_bytes=readback_bytes)
        return dict(shares, **({"from": _kcheck.DIRECT_BUDGET_FROM} if raised else {}))
    except Exception as e:                              # noqa: BLE001
        return {"unknown": f"{type(e).__name__}: {str(e)[:200]}"}


def short_of(err, arch: Optional[str]) -> dict:
    """``{"short": sentence}`` for a refusal that has a short sentence (``ktime/refusal_short.py``:
    five or six words, what happened and what to click), else ``{}``. It rides a refusal reply
    beside ``error``, which stays the whole message."""
    from ..ktime import refusal_short
    words = refusal_short.short_words(getattr(err, "code", None), getattr(err, "detail", None), arch)
    return {"short": words} if words else {}


def path_hint(cfg: _OpConfig, name: str, body: dict, err) -> Optional[str]:
    """The other capture path's request for a refusal of this one, or None."""
    return probe_hint(cfg, name, body, err) or sass_hint(body, err)
