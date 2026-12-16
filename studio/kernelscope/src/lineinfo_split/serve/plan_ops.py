"""/api/plan, plan_generate, plan_eval, plan_trust, plan_convert: the plan file (docs/LAUNCH_PLAN.md).

The ops read, save, generate, evaluate, grant and convert a subject's plan. Its files and their
evaluation are plan_files'; the plan a GPU verb launches under is plan_lookup's. A toml plan is
data resolved in the serve; a python plan runs in a subprocess (plan_eval), never here.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import stat
import sys
import time
from typing import Optional, Tuple

from rsi_core.io import atomic_path

from ..names import is_twin
from ..plan_eval import (PLAN_BENCH_KEYS, TIMED_KEY, DEFAULT_FORMAT, FORMAT_EXT, FORMATS, PlanError,
                         load_toml_state, plan_text_hash)
from . import plan_files, plan_infile_layer, plan_lookup, plan_names, providers
from .plan_import import _import_marker, _import_refusal, generate_import_default
from .op_reads import checked_read
from .plan_names import (_PLAN_NAME_RE, _prev_path, _read_json, _read_text, _req400,
                         EVAL_LOCK_SUFFIX, MAIN_PLAN, base_stem, name_suffix, PLAN_NAME_SEP,
                         plan_name_arg)
from .plan_render import (_merge_toml_text, _render_python,
                          render_toml, _source_launch, default_plan_facts, generated_args,
                          placeholder_note, render_python_state, render_toml_state, MADE_UP_MARK)
from .plan_subproc import _summary
from .plan_wire import (add_plan_note, bench_table_of, rules_at_risk, rules_check_draws,
                        state_from_resolved)
from .validate import (_OpConfig, _ms, _req_name, bool_arg, checked, raise_bad_request, raise_refusal,
                       Refusal, returns_refusals)

Reply = Tuple[int, dict]

# Every key each op reads; anything else is refused, so a misspelled `source` cannot silently
# turn a save into a read.
PLAN_KEYS = plan_files.PLAN_SUBJECT_KEYS | {"source", "format", "comments", "copy_from",
                                            "program", "allow_broken", "update"}
PLAN_GENERATE_KEYS = plan_files.PLAN_SUBJECT_KEYS | {"write", "format", "comments", "launch"}
PLAN_EVAL_KEYS = plan_files.PLAN_SUBJECT_KEYS | {"source", "format", "shape"}
PLAN_TRUST_KEYS = plan_files.PLAN_SUBJECT_KEYS
PLAN_CONVERT_KEYS = plan_files.PLAN_SUBJECT_KEYS | {"to", "write"}
# The launch keys a run takes from the plan when the request leaves them unset (run/resolve.py).
PLAN_RUN_KEYS = ("grid", "block", "shmem", "dims", "gpu_type", "args",
                 "input", "bench", "timeout", "cooperative", "gpu_count", "multi_gpu")
# What a write-through (plan_generate/plan_convert with write: true) adds from the read reply. The evaluation's
# state (on_run, resolved_stale, stale_why, resolved_error, at_risk) is among them: the page adopts this reply
# in place of its plan, so an old refusal must not outlive the text it was about.
_WRITTEN_KEYS = ("resolved", "summary", "h5", "path", "exists", "previous", "import", "infile",
                 "on_run", "resolved_stale", "stale_why", "resolved_error", "at_risk")
_SUBJECT_REPLY_KEYS = ("kind", "name", "function", "symbol", "symbol_note", "short", "label")


def _format_arg(body: dict, key: str = "format") -> Optional[str]:
    fmt = body.get(key)
    if fmt is not None and fmt not in FORMATS:
        raise_bad_request(f"'{key}' must be one of {list(FORMATS)} (got {fmt!r})")
    return fmt


def _no_plan(error: str, **extra) -> Refusal:
    """A 200 refusal (stage request) about the subject's plan file."""
    return Refusal((200, {"ok": False, "stage": "request", **extra, "error": error}))


# ---------------------------------------------------------------------------------------------
# The default plan


def generate_default(cfg: _OpConfig, sub: dict, fmt: str = None,
                     comments: bool = False, launch: Optional[str] = None,
                     facts_out: Optional[dict] = None):
    """A readable default plan -> ``(source, notes, refusal)``; both formats render the same facts.

    ``facts_out`` receives ``args`` (generated_args) and ``placeholders`` (the values nothing
    stated, which the plan makes up).
    """
    fmt = fmt or DEFAULT_FORMAT
    if _import_marker(cfg, sub) is not None:
        # an imported kernel has no signature: its default replays its newest captured launch
        return generate_import_default(cfg, sub, fmt, launch)
    if launch is not None:
        return None, [], _import_refusal(
            "param_bytes_not_import", "'launch' picks a captured launch of "
            "an imported kernel; this kernel's plan comes from its signature")
    # A project target defaults from the project entry (dims, launch, shmem, h5 bindings): the
    # generic default ran nanochat's rmsnorm with no dynamic shmem and faulted the GPU.
    psub = plan_files.project_subject_of(cfg, sub)
    launch, refusal = plan_files.subject_launch_facts(cfg, psub or sub)
    if refusal is not None:
        p = refusal[1]
        return None, [], (200, {"ok": False, "stage": p.get("stage", "subject"),
                                "error": p.get("error", "dry run refused"),
                                "code": p.get("code"), "dry": p})
    facts = default_plan_facts(sub, **launch, hint=None if psub else _source_launch(cfg, sub, launch))
    if facts_out is not None:
        facts_out["args"] = generated_args(facts)
        facts_out["placeholders"] = list(facts.get("placeholders") or ())
    notes = []
    if facts.get("symbol_note"):
        notes.append(facts["symbol_note"])
    if facts.get("block_note"):
        notes.append(f"block {facts['block']} " + facts["block_note"]
                     + (f", grid {facts['grid']} too" if facts.get("for_n_note")
                        == facts["block_note"] else ""))
    if placeholder_note(facts):
        notes.append(placeholder_note(facts))
    if fmt == "toml":
        return render_toml(facts, comments), notes, None
    return _render_python(facts, comments), notes, None


# ---------------------------------------------------------------------------------------------
# The read reply


def _read_payload(cfg: _OpConfig, sub: dict, generated: Optional[str] = None,
                  gen_notes=None, gen_format: Optional[str] = None, *, main_only: bool = False) -> dict:
    """The read reply; ``format`` is the file's, else the generated default's. ``main_only``: the
    subject's main plan is its function's only plan and no import marker is beside it, as a serve
    read checked (_read_in_serve), so the reply reads no other plan and no import record."""
    fmt_file = plan_files.plan_format_of(sub)
    fmt = fmt_file or gen_format or DEFAULT_FORMAT
    py, rj, h5 = plan_files.plan_paths(sub, fmt)
    src = _read_text(py)
    infile = plan_infile_layer.subject_layer(sub)
    resolved, why = _read_json(rj)
    doc = resolved
    if resolved is not None and "bench_table" not in resolved:
        table = bench_table_of(resolved, fmt, src)
        if isinstance(table, dict):
            resolved = dict(resolved, bench_table=table)
    stale_why, run_would = plan_lookup.on_run(cfg, sub, fmt_file, src, resolved, infile)
    out = {"ok": True, "stage": "done",
           "subject": {k: sub[k] for k in _SUBJECT_REPLY_KEYS if k in sub},
           "path": py, "exists": src is not None,
           "format": fmt, "formats": list(FORMATS),
           "default_format": DEFAULT_FORMAT,
           "source": src if src is not None else generated,
           "generated": src is None and generated is not None,
           "resolved": resolved,
           "resolved_stale": bool(resolved and stale_why),
           "h5": h5 if os.path.isfile(h5) else None,
           "summary": _summary(resolved, default_gpu=getattr(cfg, "gpu_type", None))}
    if infile is not None:
        # the kernel's #plan comment, read-only here, with the blocks it sits on and every key it takes from
        # them; the explicit plan above merges on top
        explicit = {}
        if fmt_file == "toml" and src:
            with contextlib.suppress(PlanError):
                explicit = load_toml_state(src)
        out["infile"] = plan_infile_layer.shown_layer(infile, explicit)
        # a Python plan file's code runs on top of the blocks and may set any key, and a read never runs it to
        # find out which, so the read says only that it is there
        out["infile"]["python_plan"] = fmt_file == "python" and src is not None
    if stale_why:
        out["stale_why"] = stale_why
    if run_would is not None:
        out["on_run"] = run_would
    if main_only and rules_check_draws(resolved):
        # A serve read never draws fills, which regenerates their bytes, and a warm worker answers
        # from the draws it already made, so an unstamped evaluation's read is the worker's.
        raise _HandBack("the evaluation has no fill-rules stamp, and checking it draws fills")
    risk = rules_at_risk(resolved)
    if risk is not None:
        out["at_risk"] = risk
    if fmt == "python" and src is not None:
        out.update(_header_facts(cfg, sub, src))
    prev = [_prev_path(sub, f) for f in FORMATS if f != fmt]
    prev = [p for p in prev if os.path.isfile(p) and not os.path.islink(p)]
    if prev:
        out["previous"] = prev[0]
    # two plan files exist only by hand: say which one is the plan, never guess silently
    both = [f for f in FORMATS if _read_text(
        os.path.join(sub["dir"], sub["stem"]) + FORMAT_EXT[f]) is not None]
    if len(both) > 1:
        other = [f for f in both if f != fmt][0]
        out.setdefault("notes", []).append(
            f"both a {fmt} and a {other} plan file exist; the {fmt} one is "
            f"the plan — a save in either format retires the other to .prev")
    if sub["kind"] == "project":
        out["subject"]["project"] = sub["project"]
        out["subject"]["target"] = sub["target"]
    out["plan_name"] = sub.get("plan_name") or MAIN_PLAN
    out["plans"] = ([_plan_row(MAIN_PLAN, fmt, py, src, doc, infile)] if main_only and fmt_file
                    else named_plans(sub))
    if why is not None:
        out["resolved_error"] = why
    if gen_notes:
        out["notes"] = list(gen_notes)
    from .import_plan_view import plan_import_block
    imp = None if main_only else plan_import_block(cfg, sub, fmt, out.get("source"), resolved,
                                                   saved=src is not None)
    if imp is not None:
        out["import"] = imp
    return out


def _header_facts(cfg: _OpConfig, sub: dict, src: str) -> dict:
    """A python plan's header module, found by text analysis only: the read op stays hermetic."""
    from ..plan_eval import header_name
    from . import plan_header
    try:
        hname = header_name(src)
    except PlanError as e:
        return {"header_error": str(e)}
    return {"header": plan_header.info(cfg, sub, hname)} if hname else {}


def _plan_names(sub: dict) -> set:
    """The names of the subject's function's plans that have a file, from one directory listing."""
    base = base_stem(sub)
    d = os.path.dirname(os.path.join(sub["dir"], base))
    head = os.path.basename(base)
    names = set()
    try:
        files = [] if os.path.islink(d) else os.listdir(d)
    except OSError:
        files = []
    for f in files:
        for ext in (FORMAT_EXT[fmt] for fmt in FORMATS):
            if not f.endswith(ext):
                continue
            stem = f[:-len(ext)]
            if stem == head:
                names.add(MAIN_PLAN)
            elif stem.startswith(head + PLAN_NAME_SEP):
                nm = stem[len(head) + 1:]
                if _PLAN_NAME_RE.fullmatch(nm) and nm != MAIN_PLAN:
                    names.add(nm)
    return names


def named_plans(sub: dict) -> list:
    """Every plan of the subject's function, main first: ``[{name, format, path, evaluated, hash8?}]``.

    ``evaluated``: the resolved plan holds the hash of the file's current text. Hermetic.
    """
    base = base_stem(sub)
    infile = plan_infile_layer.subject_layer(dict(sub, stem=base))
    names = _plan_names(sub)
    if infile is not None:
        names.add(MAIN_PLAN)                # the in-file layer alone is the kernel's main plan
    out = []
    for nm in sorted(names, key=lambda n: (n != MAIN_PLAN, n)):
        one = {"dir": sub["dir"], "stem": base + name_suffix(None if nm == MAIN_PLAN else nm)}
        fmt = plan_files.plan_format_of(one)
        if fmt is None:
            continue
        path, rj, _h5 = plan_files.plan_paths(one, fmt)
        out.append(_plan_row(nm, fmt, path, _read_text(path), _read_json(rj)[0], infile))
    return out


def _plan_row(nm: str, fmt: str, path: str, src: Optional[str], doc: Optional[dict],
              infile: Optional[dict] = None) -> dict:
    """One plan's row of :func:`named_plans`, from its text, its kernel's in-file layer and its
    resolved plan as read."""
    explicit = src if src is not None else ("" if infile is not None else None)
    row = {"name": nm, "format": fmt, "path": path,
           "evaluated": bool(doc and explicit is not None and doc.get("hash")
                             == plan_text_hash(explicit, plan_infile_layer.infile_text(infile)))}
    if doc and doc.get("hash"):
        row["hash8"] = str(doc["hash"])[:8]
    return row


def _write_through(cfg: _OpConfig, sub: dict, fmt: str, text: str, out: dict) -> None:
    """``write: true``: save and evaluate ``text``, and say so on ``out``."""
    err, moved, out["eval"] = plan_files.install_and_evaluate(cfg, sub, fmt, text)
    raise_refusal(err or None)
    out.update({k: v for k, v in _read_payload(cfg, sub).items() if k in _WRITTEN_KEYS})
    out["saved"] = True
    out["broken"] = not out["eval"].get("ok")
    if moved:
        out["retired"] = moved
    _mark_made_up(cfg, sub, fmt, text, out.get("placeholders"), out)


def _made_up_key(sub: dict, text: str) -> str:
    """The key of ``text``'s made-up record: the plan's identity, its in-file layer included
    (plan_text_hash), which is the hash a run's plan wire carries. The file's sha256 alone misses
    a kernel whose source holds a #plan layer. Every writer of a record keys it here
    (kernel_new and copies once keyed the sha256 and overwrote the save's own record)."""
    layer = plan_infile_layer.infile_text(plan_infile_layer.subject_layer(sub))
    return plan_text_hash(text, layer)


def _mark_made_up(cfg: _OpConfig, sub: dict, fmt: str, text: str, placeholders, out: dict) -> None:
    """A generated default saved as it was generated is marked as kernel_new marks its own
    (plan_names.record_made_up), so a run of it leads with the made-up-sizes warning
    (run/default_launch.py:made_up_sizes) until an edit changes the text. Unmarked, the Warp
    timeline ran bh09's init on the default's 4096-element buffers, hit its guard, and nothing
    said the sizes were made up. The record keys the plan's identity, its in-file layer
    included (plan_text_hash), which is the hash a run's plan wire carries. A record that cannot
    be written is said on ``out``, never raised: the save it follows already stands."""
    if not placeholders or sub.get("kind") != "artifact":
        return
    try:
        plan_file = os.path.basename(plan_files.plan_paths(sub, fmt)[0])
        plan_names.record_made_up(cfg.workdir, sub["name"], plan_file, _made_up_key(sub, text),
                                  placeholders)
    except Exception as e:  # noqa: BLE001 - advisory, after the save
        why = str(e) or e.__class__.__name__    # OSError() has no text (item 17)
        out["made_up_warning"] = (f"this plan's sizes are made up ({', '.join(map(str, placeholders))}), "
                                  f"but that could not be recorded ({why}), so a run of it does not warn")


#: a generated plan's header now, and before the product was renamed: a default the page generated under the old
#: name and saves after the update is still the generated default, so its made-up sizes still warn
_HEADER_NOW, _HEADER_BEFORE = "# CUDA Explorer plan for", "# KernelScope plan for"


def _generated_placeholders(cfg: _OpConfig, sub: dict, fmt: str, text: str, out: dict) -> list:
    """The placeholders of the generated default that ``text`` is byte for byte, else []: a verb
    pressed on the page's unsaved default saves that text through the plan op (_plan_save).
    Advisory and after the save, so a generation that raises, or refuses in both comment modes,
    is said on ``out`` as ``made_up_warning`` and gives [], never an error: a silent miss would
    leave a made-up plan unnoticed."""
    if MADE_UP_MARK not in text:
        return []
    refusals = []
    try:
        for comments in (False, True):
            facts: dict = {}
            gen, _notes, err = generate_default(cfg, sub, fmt, comments, facts_out=facts)
            if err is None and text in (gen, gen.replace(_HEADER_NOW, _HEADER_BEFORE, 1)):
                return list(facts.get("placeholders") or ())
            if err is not None:
                refusals.append((err[1] or {}).get("error") or "the plan generator refused")
    except Exception as e:  # noqa: BLE001 - the save already stands
        why = str(e) or e.__class__.__name__    # AssertionError() has no text (item 17)
    else:
        if len(refusals) < 2:       # a mode generated another text: this is not the default
            return []
        why = refusals[-1]
    out["made_up_warning"] = (f"this plan may be the generated default, whose sizes are made up, "
                              f"but that could not be checked ({why}), so a run of it may not warn")
    return []


# ---------------------------------------------------------------------------------------------
# copy_from


# copy_from's cross-artifact spelling "<artifact>:<function>"; a lone "::" is a C++ scope.
_COPY_FROM_RE = re.compile(r"^([^:]+):(?!:)(.+)$")


def _plan_dir_files(state, plan_dir: str) -> list:
    """The bare h5 file names a parsed toml plan resolves in its own directory: lost by a copy elsewhere."""
    out = []

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k == "h5" and isinstance(x, str) and x \
                        and not os.path.isabs(x) and os.sep not in x \
                        and os.path.isfile(os.path.join(plan_dir, x)):
                    out.append(x)
                else:
                    walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(state)
    return sorted(set(out))


def _copy_source(cfg: _OpConfig, body: dict):
    """``(source subject, copy_from as sent)`` for ``copy_from``: a function of this artifact,
    ``"<artifact>:<function>"``, either with ``@<plan name>``."""
    cf = body.get("copy_from")
    if not isinstance(cf, str) or not cf.strip() or len(cf) > 1024:
        raise_bad_request("'copy_from' must be a function name (this artifact's) or "
                          "\"<artifact>:<function>\"")
    # "<function>@<plan name>"; the name is read as sent, so "timing\n" is no plan name
    _raw_fn, at, pn_part = cf.rpartition(PLAN_NAME_SEP)
    cf = cf.strip()
    fn_part = cf.rpartition(PLAN_NAME_SEP)[0] if at else ""
    src_pname = checked(*plan_name_arg(pn_part, "copy_from")) if at and fn_part else None
    cf_fn = fn_part if at and fn_part else cf
    m = _COPY_FROM_RE.match(cf_fn)
    if m:
        src_body = {"name": m.group(1), "function": m.group(2)}
    else:
        src_body = {k: body[k] for k in ("name", "project", "target") if body.get(k) is not None}
        src_body["function"] = cf_fn
    if src_pname:
        src_body["plan_name"] = src_pname
    return checked(*plan_files.subject_of(cfg, src_body, plan_files.PLAN_SUBJECT_KEYS,
                                          op="plan")), cf



def _copy_plan_inputs(cfg: _OpConfig, text: str, source_sub: dict, destination_sub: dict,
                      *, fresh_directory: bool = False) -> None:
    """Copy carried facts into a fresh plan directory; never redirect an existing plan."""
    from rsi_core.io import sha256_stream
    from ..launch.roots import allowed_roots, carried_h5_path, h5_bindings, under_root
    from ..nofollow import atomic_output, open_nofollow
    source_path, resolved, _h5 = plan_files.plan_paths(source_sub, "toml")
    destination_path = plan_files.plan_paths(destination_sub, "toml")[0]
    source_dir, destination_dir = os.path.dirname(source_path), os.path.dirname(destination_path)
    if os.path.realpath(source_dir) == os.path.realpath(destination_dir):
        return
    try:
        values = list(h5_bindings(load_toml_state(text)))
    except PlanError:
        return  # A broken plan may still be copied as written.
    # A template's expanded paths live in the selected stem's saved evaluations.
    filename = os.path.basename(resolved)
    shape_prefix = filename.removesuffix('.resolved.json') + plan_files.SHAPE_SEP
    for name in os.listdir(source_dir):
        if name == filename or (name.startswith(shape_prefix) and name.endswith('.resolved.json')):
            doc, _why = _read_json(os.path.join(source_dir, name))
            if isinstance(doc, dict) and doc.get('schema') == 'lineinfo-split/plan@1':
                values.extend(h5_bindings(doc))
    roots = allowed_roots(cfg)
    writable = [os.path.realpath(cfg.data_dir), os.path.realpath(cfg.workdir)]
    pending = []
    for value in dict.fromkeys(values):
        source = carried_h5_path(source_dir, value)
        if not os.path.lexists(os.path.dirname(source)):
            continue
        destination = carried_h5_path(destination_dir, value)
        if (not under_root(os.path.realpath(source), roots)
                or not under_root(os.path.realpath(destination), writable)
                or not under_root(os.path.realpath(destination), [os.path.realpath(destination_dir)])
                or any(os.path.islink(path) for path in (
                    os.path.join(destination_dir, '.inputs'), os.path.dirname(destination)))):
            raise Refusal(_req400('A plan-owned input resolves outside its owner directory',
                                 code='plan_input_conflict'))
        try:
            with os.fdopen(open_nofollow(source, os.O_RDONLY), 'rb') as incoming:
                if os.path.lexists(destination):
                    with os.fdopen(open_nofollow(destination, os.O_RDONLY), 'rb') as existing:
                        if sha256_stream(incoming) != sha256_stream(existing):
                            raise Refusal(_req400('The destination already owns different input bytes', code='plan_input_conflict'))
                else:
                    pending.append((source, destination))
        except OSError:
            raise Refusal(_req400('A plan-owned input is missing or unreadable', code='plan_input_unavailable'))
    # Buckets are shared by plans in this directory. Introducing one could
    # redirect a neighbor's live binding even if this save later refuses.
    if pending and not fresh_directory and os.path.isdir(destination_dir) and any(
            name != '.inputs' for name in os.listdir(destination_dir)):
        raise Refusal(_req400('Carried inputs need a fresh plan directory; existing plans are unchanged',
                              code='plan_input_conflict'))
    for source, destination in pending:
        with os.fdopen(open_nofollow(source, os.O_RDONLY), 'rb') as incoming:
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            with atomic_output(destination, 'wb') as outgoing:
                shutil.copyfileobj(incoming, outgoing)


def _copy_plan(cfg: _OpConfig, sub: dict, body: dict, fmt: Optional[str]):
    """The text ``copy_from`` saves -> ``(text, fmt, info)``.

    Without ``source`` the file is copied as written. With a toml ``source``, its keys go over the
    copy: a top-level value replaces, a table merges key by key.
    """
    src_sub, cf = _copy_source(cfg, body)
    label = src_sub.get("label") or cf
    same_dir = os.path.realpath(src_sub["dir"]) == os.path.realpath(sub["dir"])
    if same_dir and src_sub["stem"] == sub["stem"]:
        # the advice keeps the request's own address, so following it edits this plan
        pn = sub.get("plan_name")
        which = ", ".join(k for k in ("project", "target", "name", "function") if body.get(k) is not None) \
            + (f", plan_name: {pn!r}" if pn not in (None, MAIN_PLAN) else "")
        raise_bad_request(f"copy_from {cf!r} names this same plan ({label}), so a copy changes nothing: "
                          f"for a TOML plan, plan {{{which}, update: {{...}}}} edits its args, "
                          "places, bench, gpu_count, multi_gpu and h5_every_gpu in place; any other key, or "
                          "a Python plan, needs the whole plan as source")
    src_fmt = plan_files.plan_format_of(src_sub)
    text = _read_text(plan_files.plan_paths(src_sub, src_fmt)[0]) if src_fmt else None
    if text is None:
        raise Refusal(_req400(
            f"copy_from {cf!r}: {label} has no saved plan to copy; plan "
            f"{{function: {src_sub['function']!r}, comments: true}} shows "
            "its generated default", code="no_plan"))
    src = body.get("source")
    info = {"name": src_sub["name"], "function": src_sub["function"], "format": src_fmt}
    if src_sub.get("plan_name") not in (None, MAIN_PLAN):
        info["plan_name"] = src_sub["plan_name"]
    if src is None and fmt is not None and fmt != src_fmt:
        raise_bad_request(f"copy_from {cf!r}: that plan is {src_fmt}, not {fmt}; copy it as it "
                          "is, then plan_convert {to: ...} converts it")
    if src_fmt == "python" and (src is not None or not same_dir):
        raise_bad_request(f"copy_from {cf!r} is a python plan: it copies only as written (no "
                          "'source' over it) and only within its own plan directory (its header "
                          "module and data files live there)")
    state = None
    if src_fmt == "toml":
        try:
            state = load_toml_state(text)
        except PlanError as e:
            raise_bad_request(f"copy_from {cf!r}: its plan does not parse ({e}); fix it first")
    if src is not None:
        text, over, state = _merged_copy(sub, cf, label, text, state, src, fmt)
        info["merged"] = sorted(over)
    lost = [] if same_dir or state is None else _plan_dir_files(state, src_sub["dir"])
    if lost:
        raise_bad_request(f"copy_from {cf!r}: its plan names file(s) {lost} in its own plan "
                          f"directory ({src_sub['dir']}), which this plan cannot see; copy within "
                          "that artifact, or name the .h5 by a root-relative or absolute path")
    if state is not None:
        _copy_plan_inputs(cfg, text, src_sub, sub)
    return text, src_fmt if src is None else "toml", info


def _merged_copy(sub: dict, cf: str, label: str, text: str, state: dict, src, fmt):
    """``(text, over, merged)``: a toml ``source`` merged over the copied plan.

    The copy's own text is edited (comments kept); it is re-rendered only when a text edit cannot
    say it, since a re-render made copies longer than their source.
    """
    if fmt not in (None, "toml"):
        raise_bad_request(f"copy_from with 'source' merges toml over toml; this request says "
                          f"format {fmt!r}")
    raise_refusal(plan_files.validate_source(src))
    try:
        over = load_toml_state(src)
    except PlanError as e:
        raise_bad_request(f"'source' (merged over copy_from {cf!r}) does not parse: {e}")
    merged = dict(state)
    for k, v in over.items():
        merged[k] = {**merged[k], **v} if isinstance(v, dict) and isinstance(
            merged.get(k), dict) else v
    try:
        text = _merge_toml_text(text, over, merged)
        if load_toml_state(text) != merged:
            text = None
    except (PlanError, ValueError):
        text = None
    if text is None:
        try:
            text = render_toml_state(
                merged, sub.get("label") or sub["function"],
                head=(f"# copied from {label}; this request's keys over it",))
        except ValueError as e:
            raise_bad_request(f"copy_from {cf!r}: the merged plan has no TOML spelling ({e})")
    return text, over, merged


# ---------------------------------------------------------------------------------------------
# The ops


@returns_refusals
def _op_plan(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Read or save the plan file.

    Without ``source``: read (a generated default when there is no file). With ``source``: save,
    then evaluate; a plan that does not evaluate is refused unsaved (400 plan_broken) unless
    ``allow_broken``.
    """
    if isinstance(body, dict) and body.get("program") is not None:
        from .program_ops import op_plan_program
        return op_plan_program(cfg, body)
    if isinstance(body, dict) and body.get("project") is not None and not any(
            body.get(k) is not None for k in PLAN_KEYS - {"project"}):
        # plan {project} alone: the project's programs
        from .program_ops import op_list_programs
        return op_list_programs(cfg, body)
    t0 = time.monotonic()
    if checked_read(body):
        return _read_in_serve(cfg, body, t0)
    sub = checked(*plan_files.subject_of(cfg, body, PLAN_KEYS))
    fmt = _format_arg(body)
    src = body.get("source")
    copied = None
    if body.get("copy_from") is not None:
        src, fmt, copied = _copy_plan(cfg, sub, body, fmt)
    in_place = body.get("update") is not None and src is None
    with plan_files.eval_lock(sub["dir"], sub["stem"], announce=True) if in_place else contextlib.nullcontext():
        return _plan_update_and_save(cfg, sub, body, fmt, src, copied, in_place, t0)


def _plan_update_and_save(cfg, sub, body, fmt, src, copied, in_place, t0):
    if body.get("update") is not None:
        saved = plan_files.plan_format_of(sub)
        if in_place:
            # update alone edits the saved plan, so an agent need not resend the whole TOML
            if saved is None:
                raise_bad_request("plan update without source merges into the saved plan, and this kernel's "
                                  "function has no plan file of its own yet: save one first with plan {name, "
                                  "function, source} or plan_generate {name, function, write: true}")
            if fmt not in (None, saved):
                raise_bad_request(f"plan update without source edits the saved {saved} plan, so format "
                                  f"{fmt!r} would not be read: drop format, or send the plan as source")
            # an in-file layer with no plan file: the explicit plan is empty
            src, fmt = _read_text(plan_files.plan_paths(sub, saved)[0]) or "", saved
        if (fmt or saved or DEFAULT_FORMAT) != "toml":
            raise_bad_request("plan update needs TOML source; convert a Python plan to TOML or edit its source")
        src = update_plan_source(src, body["update"], in_place=in_place)
    out = _plan_read(cfg, sub, body, fmt) if src is None else _plan_save(cfg, sub, body, fmt, src,
                                                                        copied, lock_held=in_place)
    out["elapsed_ms"] = _ms(t0)
    # a lesson's shipped plan under an edited source says so (tutorial_bundle.plan_note)
    path = out.get("path")
    if sub.get("kind") == "artifact" and sub.get("plan_name") == MAIN_PLAN \
            and isinstance(path, str) and os.path.dirname(path) == sub.get("dir"):
        try:
            add_plan_note(cfg, sub["name"], path, out)
        except Exception:                                # noqa: BLE001 — advisory
            pass
    return 200, out


def _merged_bench(old, change, *, phased_defaults=False) -> object:
    """The plan's bench with ``change`` written in: a value sets a key and None takes it out; an
    object for ``phased`` merges into its table the same way. A setting never changes whether a
    plain run is timed: written into a plan whose bench is false (or absent) the table gains
    ``timed = false``, and only ``timed`` itself turns plain runs on (true or None, which leave
    the switch out) or off (false). A table left with no settings says what the plan said before
    (false, true, or no bench at all), true for an emptied timed table, false for an emptied
    untimed one."""
    if not isinstance(change, dict):
        raise_bad_request("plan update bench must be an object of bench keys")
    if unknown := sorted(str(k) for k in change if k not in PLAN_BENCH_KEYS):
        raise_bad_request(f"plan update bench: unknown key(s) {unknown}; bench takes "
                          f"{list(PLAN_BENCH_KEYS)}")
    if change.get(TIMED_KEY) is not None and not isinstance(change[TIMED_KEY], bool):
        raise_bad_request("plan update bench.timed must be true, false or null (true and null "
                          "time plain runs, false leaves them untimed)")
    table = dict(old) if isinstance(old, dict) else {} if old is True else {TIMED_KEY: False}
    for k, v in change.items():
        if k == TIMED_KEY:
            if v is False:
                table[k] = False
            else:
                table.pop(k, None)
        elif k == "phased" and isinstance(v, dict):
            ph = dict(table["phased"]) if isinstance(table.get("phased"), dict) else {}
            for pk, pv in v.items():
                if pv is None:
                    ph.pop(pk, None)
                else:
                    ph[pk] = pv
            if ph:
                table["phased"] = ph
            elif phased_defaults or table.get("phased") is True:
                table["phased"] = True
            else:
                table.pop("phased", None)
        elif v is None:
            table.pop(k, None)
        else:
            table[k] = v
    if any(k != TIMED_KEY for k in table):
        return table
    if table.get(TIMED_KEY) is False:
        return old if old in (False, None) else False
    return True if isinstance(old, dict) or TIMED_KEY in change else old


_PHASED_DEFAULTS_NOTE = "# kernelscope: restore phased = true when Power fields are cleared\n"


def update_plan_source(source: str, update: dict, *, in_place: bool = False) -> str:
    """Edit GPU count, argument bindings, placement and the bench without losing the rest of a
    TOML plan. ``in_place`` (an update of the saved plan) refuses a text that cannot be edited where
    it stands, which would be rendered anew without its comments."""
    if not isinstance(update, dict) or set(update) - {"gpu_count", "multi_gpu", "args", "places",
                                                      "bench", "h5_every_gpu"}:
        raise_bad_request("plan update accepts multi_gpu, gpu_count, h5_every_gpu, args, places "
                          "and bench")
    if "h5_every_gpu" in update and not isinstance(update["h5_every_gpu"], bool):
        raise_bad_request("plan update h5_every_gpu must be true or false")
    try:
        state = load_toml_state(source)
        merged, over = dict(state), {}
        # TOML's true and a custom phase table run alike while edited, but clearing must recover the choice.
        # Keep that choice in the plan itself so another browser or a restarted serve can undo the edit too.
        phased_defaults = _PHASED_DEFAULTS_NOTE in source.splitlines(keepends=True)
        for key, value in update.items():
            if key == "bench":
                old = state.get("bench", state.get("benchmark"))
                if isinstance(value, dict) and "phased" in value:
                    if isinstance(value["phased"], dict):
                        phased_defaults = phased_defaults or isinstance(old, dict) and old.get("phased") is True
                    else:
                        phased_defaults = False
                new = _merged_bench(old, value, phased_defaults=phased_defaults)
                if new == old:
                    # nothing changed (a default picked on a plan that keeps none): the text stays
                    continue
                merged[key] = new
                if "benchmark" in merged:
                    # one spelling: the update writes bench
                    del merged["benchmark"]
            elif key in ("args", "places"):
                if not isinstance(value, dict):
                    raise_bad_request(f"plan update {key} must be an object")
                table = dict(state.get(key) or {})
                for name, cell in value.items():
                    if cell is None:
                        table.pop(name, None)
                    else:
                        table[name] = cell
                merged[key] = table
            else:
                merged[key] = value
            over[key] = merged.get(key)
        try:
            text = _merge_toml_text(source, over, merged)
            if load_toml_state(text) != merged:
                text = None
        except (PlanError, ValueError):
            text = None
        if text is None and in_place:
            raise_bad_request("plan update without source cannot edit the saved plan's text in place, "
                              "and rendering it anew would drop its comments: send the whole edited plan "
                              "as source instead")
        if text is None:
            text = render_toml_state(merged, "plan settings")
        text = "".join(line for line in text.splitlines(keepends=True) if line != _PHASED_DEFAULTS_NOTE)
        if phased_defaults and isinstance(merged.get("bench"), dict) and isinstance(merged["bench"].get("phased"), dict):
            text = _PHASED_DEFAULTS_NOTE + text
        return text
    except (PlanError, ValueError, TypeError) as e:
        raise_bad_request(f"plan update cannot edit this source: {e}")


# A plan read the serve answers itself: opening a kernel then never waits for its lane,
# a capacity slot or a worker spawn. Such a read sends only these keys, and the plan's files hold
# at most SERVE_READ_MAX_BYTES together, because the read holds the serve's interpreter lock and
# nothing can stop it. It finds the entry in the built cubin by its exact name in the symbol table,
# so it reads at most CUBIN_SCAN_MAX_BYTES of cubin and decodes only symbol names and two section
# names, within the caps _is_entry checks first.
_SERVE_READ_KEYS = frozenset({"name", "function", "format", "comments"})
SERVE_READ_MAX_BYTES = 1 << 20
CUBIN_SCAN_MAX_BYTES = 16 << 20


def _named_as_sent(cfg, name, function):
    """``function`` as its own built symbol (plan_files.subject_of's ``symbol_of``), so the subject
    costs a few stats; :func:`_built_as_sent` checks the cubin agrees."""
    return function, None


def _serve_read_files(sub: dict) -> Optional[int]:
    """The bytes of the subject's TOML plan and its evaluation when a serve read may answer it, by
    stat alone, else None: the main plan only, no other plan of its function (the reply lists them,
    reading each), no python file beside it, an evaluation lock a save once made, and together at
    most SERVE_READ_MAX_BYTES."""
    if sub.get("kind") != "artifact" or sub.get("plan_name") not in (None, MAIN_PLAN):
        return None
    base = os.path.join(sub["dir"], sub["stem"])
    if os.path.lexists(base + FORMAT_EXT["python"]) \
            or not os.path.isfile(base + EVAL_LOCK_SUFFIX):
        return None
    total = 0
    for path in [*plan_files.plan_paths(sub, "toml")[:2], plan_names.infile_path(sub["dir"])]:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            if path.endswith(".toml"):
                return None
            continue                         # never evaluated (stale), or no in-file layer
        except OSError:
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        total += st.st_size
    if total > SERVE_READ_MAX_BYTES or _plan_names(sub) != {MAIN_PLAN}:
        return None
    return total


def serve_read_subject(cfg_of, body) -> Optional[dict]:
    """The subject of a plan request the serve may answer itself (op_reads.as_read), else None,
    decided by stats alone, never a parse: a read of an artifact's saved main TOML plan
    (:func:`_serve_read_files`). Everything else keeps the worker: a write, a copy, an update, a
    named or project plan, a python plan, a missing plan (its default comes from the kernel's
    signature), a reference twin, an imported kernel and a big plan. ``cfg_of`` makes the request's
    config once the keys say it may be one."""
    if not isinstance(body, dict) or any(v is not None and k not in _SERVE_READ_KEYS
                                         for k, v in body.items()):
        return None
    raw = body.get("name")
    if not isinstance(raw, str) or not raw or raw.endswith(".json"):
        return None
    name, bad = _req_name(body)
    if bad is not None or name != raw or is_twin(name):
        return None
    cfg = cfg_of()
    if _imported(cfg, name):
        return None
    sub, refused = plan_files.subject_of(cfg, body, PLAN_KEYS, symbol_of=_named_as_sent)
    return sub if refused is None and _serve_read_files(sub) is not None else None


_HandBack = plan_names._HandBack           # raised by the budgeted plan file reads too


def _identity(path: Optional[str], st=None) -> tuple:
    """The cubin at ``path`` as a rebuild changes it: its path and stat identity, or the path alone
    when there is none or it cannot be stat'ed."""
    if path is not None and st is None:
        with contextlib.suppress(OSError):
            st = os.stat(path)
    if st is None:
        return (path,)
    from ..statkey import from_stat
    return (path, *from_stat(st))


def _built_as_sent(cfg: _OpConfig, sub: dict) -> Optional[tuple]:
    """The identity (:func:`_identity`) of the cubin read when the worker would key the plan by the
    function as sent (plan_files._built_symbol), and ``sub`` names its symbol as the worker would:
    no cubin (no symbol), or one with a launchable entry of exactly that name, which
    entries.resolve_symbol takes before any other rule; else None. A cubin path that is not a
    regular file, a cubin over CUBIN_SCAN_MAX_BYTES (read or not) or over _is_entry's caps is the
    worker's to resolve, and so is a name no entry has exactly."""
    from .patches import _find_cubin
    path = _find_cubin(cfg, sub["name"])
    if path is None:
        sub["symbol"] = None
        return _identity(None)
    # Opened as open_regular opens it, since a FIFO or a device at the path would hold the read,
    # which nothing can cancel, until a writer came, and read from that descriptor at most the cap
    # and one byte, since it may grow after its size check.
    from ..nofollow import open_regular
    try:
        fd = open_regular(path, max_bytes=CUBIN_SCAN_MAX_BYTES)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        data = os.read(fd, CUBIN_SCAN_MAX_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    ok = len(data) <= CUBIN_SCAN_MAX_BYTES and _is_entry(data, sub["function"])
    return _identity(path, st) if ok else None


# The caps on what _is_entry decodes. A cubin's entry has a handful of sections (its text, info,
# constant bank, relocations and shared memory), so a real cubin of a few hundred entries has a few
# thousand sections, and SERVE_READ_MAX_SECTIONS lets one of SERVE_READ_MAX_SYMBOLS entries pass
# while bounding the walk of the section headers that finding .symtab takes.
SERVE_READ_MAX_SYMBOLS = 4096
SERVE_READ_MAX_SECTIONS = 4 * SERVE_READ_MAX_SYMBOLS
SERVE_READ_MAX_NAME_BYTES = 1 << 20
# The section shapes _is_entry passes, every one a cubin (EM_CUDA) has: SHT_NULL, PROGBITS, STRTAB,
# NOTE and NOBITS, any processor type (.nv.info and its kin), the one SHT_SYMTAB, which is .symtab,
# and SHT_RELA and SHT_REL of their entries' sizes. A compressed section, and one past the file's
# end but SHT_NOBITS, are the worker's.
_PLAIN_SECTIONS = frozenset({0, 1, 3, 7, 8})
_RELOC_ENTSIZE = {4: 24, 9: 16}


def _is_entry(cubin: bytes, function: str) -> bool:
    """Whether ``function`` is exactly a launchable entry's symbol (entries.entry_catalog's, so
    neither an internal helper nor a data string), from the symbol table alone, with no demangle.
    A cubin over the caps above, or with a section shape the worker refuses, is handed back."""
    import struct
    from rsi_core.elf_sections import EM_CUDA, SHF_COMPRESSED, SHT_NOBITS, SHT_SYMTAB, iter_symtab, sections
    from ..entries import _INTERNAL_SYM, _entry_symbols
    if _INTERNAL_SYM.match(function):
        return False
    try:
        secs = sections(cubin, plain=True, max_sections=SERVE_READ_MAX_SECTIONS,
                        max_name_bytes=SERVE_READ_MAX_NAME_BYTES)
        if struct.unpack_from("<H", cubin, 18)[0] != EM_CUDA:
            return False
        named = [j for j, s in enumerate(secs) if s.name == ".symtab"]
        if len(named) != 1 or secs[named[0]].entsize != 24:
            return False
        sym_idx = named[0]
        for j, s in enumerate(secs):
            if (s.flags & SHF_COMPRESSED) \
                    or (s.type != SHT_NOBITS and s.offset + s.size > len(cubin)) \
                    or not (s.type in _PLAIN_SECTIONS or 0x70000000 <= s.type <= 0x7FFFFFFF
                            or (s.type == SHT_SYMTAB and j == sym_idx)
                            or _RELOC_ENTSIZE.get(s.type) == s.entsize):
                return False
        return function in _entry_symbols(iter_symtab(
            cubin, secs, max_symbols=SERVE_READ_MAX_SYMBOLS,
            max_name_bytes=SERVE_READ_MAX_NAME_BYTES))
    except Exception:                       # noqa: BLE001 — what this cannot read, the worker reads
        return False


def _imported(cfg: _OpConfig, name: str) -> bool:
    """An import marker beside the kernel, by its existence alone: its plans read its launches."""
    from ..launch.records import MARKER
    return os.path.lexists(os.path.join(cfg.workdir, name, MARKER))


@contextlib.contextmanager
def _shared_eval_lock(sub: dict):
    """Hold the plan's evaluation lock shared, without waiting and without making the file: every
    save and evaluation of the plan holds it exclusive (plan_files.eval_lock), so the files read
    under it are one save's. Raises _HandBack while one is in flight. It is opened for writing, as
    eval_lock opens it, because a save that cannot open it runs without it, and a read
    that could lock it then would show that save's text before the save rolls it back."""
    import fcntl
    from ..nofollow import open_nofollow
    path = os.path.join(sub["dir"], sub["stem"] + EVAL_LOCK_SUFFIX)
    try:
        fd = open_nofollow(path, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)
    except PermissionError:
        raise _HandBack("the plan's evaluation lock is read-only, so a save runs without it") from None
    except OSError:
        raise _HandBack("the plan has no evaluation lock") from None
    try:
        # Opened without blocking and held only when a regular file, as _built_as_sent opens the
        # cubin, since a FIFO at the path would hold the read until a writer came.
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _HandBack("the plan's evaluation lock is not a regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            raise _HandBack("a save or evaluation of the plan is in flight") from None
        yield
    finally:
        os.close(fd)


def _read_in_serve(cfg: _OpConfig, body: dict, t0: float) -> Reply:
    """A checked plan read in the serve process: the plan as it is, under its evaluation lock held
    shared, with every routing fact checked again under it. Anything else hands the request back to
    its lane (op_reads.hand_back), where the worker answers it as before."""
    from ..tutorial_bundle import shipped_plan_stems
    from .op_reads import hand_back
    try:
        sub, refused = plan_files.subject_of(cfg, body, PLAN_KEYS, symbol_of=_named_as_sent)
        if refused is not None:
            raise _HandBack("the subject")
        if shipped_plan_stems(sub["name"]):
            raise _HandBack("a lesson's kernel")    # its plan note reads the lesson's artifact
        built = _built_as_sent(cfg, sub)
        if built is None:
            raise _HandBack("the function is not a symbol of the built cubin as sent")
        with _shared_eval_lock(sub):
            if _serve_read_files(sub) is None or _imported(cfg, sub["name"]):
                raise _HandBack("the plan's files")
            with plan_names.serve_read_budget(SERVE_READ_MAX_BYTES):
                reply = _plan_update_and_save(cfg, sub, body, _format_arg(body), None, None, False,
                                              t0)
            # Another plan of the function, or a marker, made while this one was read, holds
            # another lock or none: the reply, which read neither, would no longer be the worker's.
            if _plan_names(sub) != {MAIN_PLAN} or _imported(cfg, sub["name"]):
                raise _HandBack("another plan or an import marker appeared during the read")
            # A build takes no evaluation lock, so the cubin checked before the lock must be the
            # one still there once the read is done, or the symbol may be another build's.
            from .patches import _find_cubin
            if _identity(_find_cubin(cfg, sub["name"])) != built:
                raise _HandBack("the cubin changed since its symbol was checked")
            return reply
    except _HandBack as why:
        return hand_back(str(why))


def _plan_read(cfg: _OpConfig, sub: dict, body: dict, fmt: Optional[str]) -> dict:
    """The plan file as it is, or a generated default when there is none."""
    if checked_read(body) and plan_files.plan_format_of(sub) != "toml":
        # a writer that takes no evaluation lock moved the plan: its default is the worker's
        raise _HandBack("the saved TOML plan went")
    cmt = bool_arg(body, "comments", "'comments' must be a boolean or absent")
    gen, notes = None, []
    gargs: dict = {}
    if plan_files.plan_format_of(sub, with_layer=False) is None:
        psub = plan_files.inherited_subject(cfg, sub)
        if psub is not None:
            # A project-built artifact without its own plan reads its target's plan, never a
            # fabricated default that a run verb would save over the working one.
            out = _read_payload(cfg, psub)
            out["subject"] = {k: sub[k] for k in _SUBJECT_REPLY_KEYS if k in sub}
            out["inherited"] = {
                "project": psub["project"], "target": psub["target"],
                "note": "this artifact is the build of that project "
                        "target and has no plan file of its own; runs "
                        "use the project plan — saving here writes an "
                        "artifact-level copy that overrides it"}
            return out
    if plan_files.plan_format_of(sub) is None:     # no file and no #plan block: a generated default
        gen, notes, gerr = generate_default(cfg, sub, fmt, cmt, facts_out=gargs)
        if gerr is not None:
            # no file and no signature: still a 200 read, saying so
            out = _read_payload(cfg, sub, gen_format=fmt)
            out["generate_error"] = gerr[1].get("error")
            out["generate_stage"] = gerr[1].get("stage")
            if gerr[1].get("code"):
                out["generate_code"] = gerr[1].get("code")
            return out
    out = _read_payload(cfg, sub, gen, notes, gen_format=fmt, main_only=checked_read(body))
    if out.get("generated") and gargs.get("args") is not None:
        out["generated_args"] = gargs["args"]
    return out


def _plan_save(cfg: _OpConfig, sub: dict, body: dict, fmt: Optional[str], src,
               copied: Optional[dict], *, lock_held: bool = False) -> dict:
    raise_refusal(plan_files.validate_source(src))
    allow_broken = bool_arg(body, "allow_broken", "'allow_broken' must be true, false or absent")
    fmt = fmt or plan_files.plan_format_of(sub) or DEFAULT_FORMAT
    # every launch-facts read below follows the install, so each subject's facts are read once
    with plan_files.one_launch_read():
        err, moved, ev = plan_files.install_and_evaluate(cfg, sub, fmt, src, keep_broken=allow_broken,
                                                        lock_held=lock_held)
        raise_refusal(err or None)
        out = _read_payload(cfg, sub)
        out["saved"] = True
        if copied is not None:
            out["copied_from"] = copied
        out["eval"] = ev
        out["broken"] = not ev.get("ok")
        if moved:
            out["retired"] = moved
        _mark_made_up(cfg, sub, fmt, src, _generated_placeholders(cfg, sub, fmt, src, out), out)
    return out


@returns_refusals
def _op_plan_generate(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Regenerate the default plan in ``format`` (else the existing file's
    format, else toml). ``write: true`` also saves it as the plan file —
    replacing what is there, retiring the other format's file — and
    evaluates it."""
    t0 = time.monotonic()
    sub = checked(*plan_files.subject_of(cfg, body, PLAN_GENERATE_KEYS, op="plan_generate"))
    write = bool_arg(body, "write", "'write' must be a boolean or absent")
    fmt = _format_arg(body) or plan_files.plan_format_of(sub) or DEFAULT_FORMAT
    cmt = bool_arg(body, "comments", "'comments' must be a boolean or absent")
    want = body.get("launch")
    if want is not None and not isinstance(want, str):
        raise_bad_request("'launch' must be a stored launch id (a string) or absent (the newest "
                          "launch of the current build)")
    facts: dict = {}
    gen, notes = checked(*generate_default(cfg, sub, fmt, cmt, want, facts_out=facts))
    out = {"ok": True, "stage": "done", "source": gen, "notes": notes,
           "format": fmt, "placeholders": facts.get("placeholders") or [],
           "subject": {k: sub[k] for k in ("kind", "name", "function",
                                           "label")}}
    if plan_files.inherited_subject(cfg, sub) is not None:
        out["note"] = ("this artifact inherits its project target's plan; "
                       "a written default overrides that working plan for "
                       "this artifact")
    if write:
        _write_through(cfg, sub, fmt, gen, out)
    out["elapsed_ms"] = _ms(t0)
    return 200, out


@returns_refusals
def _op_plan_eval(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Evaluate the plan file (``source`` saves first, in ``format``) and
    write the resolved plan + inputs .h5. The reply carries the resolved
    plan, the summary and any structured error ``{stage, error, tb}``.
    Unlike ``/api/plan``, a ``source`` that does not evaluate is still
    saved (and reported): this op exists to show the evaluation.

    A ``format`` without ``source`` must match the existing file: the hermetic predicate lets a
    ``format: "toml"`` eval through on a --no-allow-run server, so it may never reach a python file.
    A ktime check, hermetic too, keeps the same rule when it evaluates in place (plan_lookup.EVALUATE_TOML).
    """
    t0 = time.monotonic()
    sub = checked(*plan_files.subject_of(cfg, body, PLAN_EVAL_KEYS, op="plan_eval"))
    fmt = _format_arg(body)
    shape = body.get("shape")
    if shape is not None and (not isinstance(shape, str) or not _PLAN_NAME_RE.fullmatch(shape)):
        raise_bad_request("'shape' must be the name of one of the plan's [shapes.<name>] tables "
                          f"(a word; got {shape!r})")
    src = body.get("source")
    made_up: dict = {}      # _mark_made_up's word when its record could not be written
    if src is not None:
        raise_refusal(plan_files.validate_source(src))
        fmt = fmt or plan_files.plan_format_of(sub) or DEFAULT_FORMAT
        err, _moved, ev = plan_files.install_and_evaluate(cfg, sub, fmt, src)
        raise_refusal(err or None)
        # an evaluated source is saved too: the untouched default is marked as a save marks it
        _mark_made_up(cfg, sub, fmt, src, _generated_placeholders(cfg, sub, fmt, src, made_up), made_up)
    else:
        # a shape is evaluated after the plan's own evaluation, as a run does
        fmt = _existing_format(sub, fmt, shape)
        ev = ({"ok": True, "stage": "done", "shape": shape} if shape is not None
              else plan_files.evaluate_subject(cfg, sub, fmt))
    if shape is not None and ev.get("ok"):
        # the point's reply, refused or not, with the save's made-up word: the save already
        # stands (item 18; plan_lookup raises shape_not_found itself)
        try:
            code, point = _eval_point(cfg, sub, shape, t0)
        except Refusal as r:
            r.reply[1].update(made_up)
            raise
        return code, {**point, **made_up}
    out = _read_payload(cfg, sub)
    out["ok"] = bool(ev.get("ok"))
    out["stage"] = ev.get("stage", "done")
    if not ev.get("ok"):
        out["error"] = ev.get("error")
        # grant_required rides top-level: it names the plan_trust grant this exact text needs
        for k in ("tb", "stderr", "code", "grant_required"):
            if ev.get(k):
                out[k] = ev[k]
    out["eval"] = ev
    out.update(made_up)
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _existing_format(sub: dict, fmt: Optional[str], shape: Optional[str]) -> str:
    """The plan file's own format; a ``format`` naming the other refuses."""
    have = plan_files.plan_format_of(sub)
    if have is None and shape is not None:
        raise _no_plan(f"no plan file for {sub['label']} — POST /api/plan with 'source' first")
    if have is None:
        raise _no_plan(f"no plan file for {sub['label']} — POST /api/plan with 'source', or "
                       "/api/plan_generate {write: true}", code="plan_not_found")
    if fmt is not None and fmt != have:
        raise _no_plan(f"the plan file for {sub['label']} is {have}, not {fmt} — send format: "
                       f"{have!r} (or no format)")
    return have


def _eval_point(cfg: _OpConfig, sub: dict, shape: str, t0: float):
    """Evaluate one ``[shapes.<name>]`` point into its cache exactly as a run would."""
    pname = sub.get("plan_name")
    ref = {"shape": shape}
    if pname and pname != MAIN_PLAN:
        ref["name"] = pname
    if sub["kind"] == "project":
        ref.update(project=sub["project"], target=sub["target"])
    doc, _pdir, refusal, info = plan_lookup.plan_for_launch(
        cfg, sub["name"], sub["function"], ref, evaluate=plan_lookup.EVALUATE_ANNOUNCED)
    raise_refusal(refusal)
    out = _read_payload(cfg, sub)
    out.update(ok=doc is not None, stage="done" if doc is not None
               else "eval", shape=shape, resolved=doc,
               summary=_summary(doc, default_gpu=getattr(cfg, "gpu_type", None)))
    if doc is None:
        out["error"] = f"no evaluation of shape {shape!r} could be made"
    out["eval"] = dict((info or {}).get("evaluated") or {"cached": True}, ok=doc is not None)
    out["elapsed_ms"] = _ms(t0)
    return 200, out


@returns_refusals
def _op_plan_trust(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/plan_trust — grant THIS plan text local python evaluation
    under ``trust.local_python=ask`` (docs/subject_graph/PLAN.md, "Trust and
    identity").

    The grant (``<stem>.grants.json``) covers the sha256 of the plan text and its header module, so
    editing either re-prompts. Only a human principal may grant: an agent asking for trust is what
    the setting exists to stop.
    """
    t0 = time.monotonic()
    actor = getattr(cfg, "actor", "unknown") or "unknown"
    if not actor.startswith("human:"):
        return 403, {"ok": False, "stage": "trust",
                     "error": "only a human principal may grant local "
                              "python trust — this request's principal is "
                              f"{actor!r}"}
    sub = checked(*plan_files.subject_of(cfg, body, PLAN_TRUST_KEYS, op="plan_trust"))
    fmt = plan_files.plan_format_of(sub)
    if fmt != "python":
        raise _no_plan(f"no python plan file for {sub['label']} — grants cover python plans "
                       "only (a toml plan is data and needs none)")
    src = _read_text(plan_files.plan_paths(sub, fmt)[0])
    if src is None:
        raise _no_plan(f"no python plan file for {sub['label']}")
    from . import plan_header
    material = providers.plan_trust_material(src, plan_header.eval_header_dirs(cfg, sub["dir"]))
    try:
        grant = providers.record_grant(sub["dir"], sub["stem"], material, actor)
    except OSError as e:
        return 500, {"ok": False, "stage": "persist", "error": f"cannot write the grant file: {e}"}
    return 200, {"ok": True, "stage": "done", "label": sub["label"],
                 "granted": grant,
                 "trust_local_python": getattr(cfg, "trust_local_python",
                                               providers.DEFAULT_TRUST),
                 "elapsed_ms": _ms(t0)}


@returns_refusals
def _op_plan_convert(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Convert the subject's plan to the other format.

    toml -> python is pure text. python -> toml starts from the last good evaluation; buffers the
    evaluator materialized are frozen into a content-bound H5 file. ``write: true`` also saves and
    evaluates the converted text.
    """
    t0 = time.monotonic()
    sub = checked(*plan_files.subject_of(cfg, body, PLAN_CONVERT_KEYS, op="plan_convert"))
    to = _format_arg(body, "to")
    if to is None:
        raise_bad_request("missing 'to' (the target format: toml | python)")
    write = bool_arg(body, "write", "'write' must be a boolean or absent")
    have = plan_files.plan_format_of(sub)
    if have is None:
        raise _no_plan(f"no plan file for {sub['label']} to convert — /api/plan_generate picks "
                       "the format of a new plan", code="plan_not_found")
    if have == to:
        raise _no_plan(f"the plan for {sub['label']} is already {to}")
    out_src, notes = (_toml_to_python(sub, have) if to == "python"
                      else _python_to_toml(cfg, sub, have))
    out = {"ok": True, "stage": "done", "source": out_src, "format": to,
           "from": have, "notes": notes,
           "subject": {k: sub[k] for k in ("kind", "name", "function",
                                           "label")}}
    if write:
        _write_through(cfg, sub, to, out_src, out)
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _toml_to_python(sub: dict, have: str):
    """``(text, notes)``: pure text, comments not carried over."""
    text = _read_text(plan_files.plan_paths(sub, have)[0]) or ""
    try:
        state = load_toml_state(text)
    except PlanError as e:
        raise Refusal((200, {"ok": False, "stage": e.stage,
                             "error": f"the toml plan does not parse: {e}"}))
    multi = sorted(k for k in ("shapes", "task") if k in state)
    if multi:
        raise _no_plan(f"the plan has [{'] and ['.join(multi)}]: it stays toml. kbox climb, "
                       "other consumers read TOML only, and a Python plan converts back "
                       "from ONE evaluated shape, which would drop the others",
                       code="plan_convert_task")
    try:
        return (render_python_state(state, sub["label"]),
                ["comments of the toml plan are not carried over"])
    except ValueError as e:
        raise Refusal((200, {"ok": False, "stage": "contract", "error": str(e)}))


def _python_to_toml(cfg: _OpConfig, sub: dict, have: str):
    """``(text, notes)`` from the python plan's last good evaluation.

    The resolved plan and the inputs.h5 it freezes are one evaluation's: both are read under the
    subject's lock.
    """
    if plan_infile_layer.subject_layer(sub) is not None:
        # the evaluation merged the block under the python plan's state, and a conversion renders
        # that state: it would copy the block into the plan file
        raise Refusal((200, {"ok": False, "stage": "request", "code": "plan_convert_infile",
                             "error": "this kernel's #plan comment governs it, and a python plan's "
                                      "evaluation holds the comment's keys merged in, so a "
                                      "conversion would copy them into the plan file: write the "
                                      "TOML plan by hand, or move the comment's keys into the "
                                      "python plan first"}))
    src_path, rj, h5 = plan_files.plan_paths(sub, have)
    notes = []
    with plan_files.eval_lock(sub["dir"], sub["stem"], announce=True):
        resolved, why = _read_json(rj)
        _check_convertible(resolved, why)
        # before anything reads into it: the inputs file this serve's own evaluation wrote beside this very plan
        own_inputs = plan_files._own_inputs(rj, resolved)
        cur = _read_text(src_path)
        if cur is not None and resolved.get("hash") != plan_text_hash(cur):
            notes.append("the python plan changed since its last "
                         "evaluation; the conversion reflects the "
                         "EVALUATED text")
        try:
            state, needs_data = state_from_resolved(resolved, sub)
        except ValueError as e:            # a producer-bug resolved file
            raise Refusal((200, {"ok": False, "stage": "contract", "error": str(e)}))
        head = ("# Converted from the python plan's last evaluation.",)
        if needs_data:
            data_name, frozen = _freeze_inputs(cfg, sub, h5, notes)
            state, _ = state_from_resolved(resolved, sub, data_h5=data_name)
            head = ("# Converted from the python plan's last "
                    "evaluation: computed",
                    "# inputs/expected are frozen in "
                    + data_name + " and referenced here.")
            # only from what this serve's own evaluation wrote, the resolved plan and the very inputs file frozen: any
            # other writer's may come from code that did not record modules_beside, an ordinary plan's resolved plan
            # lacks that key too, and it says nothing of the inputs file's bytes (plan_files._own_inputs)
            if own_inputs is not None and frozen == own_inputs and _text_alone_draws(cfg, sub, resolved, cur):
                # which Python text drew the data, so the workspace rules can tell that the .py.prev
                # this save leaves is still that text before they let the data file go
                from ..launch.roots import maker_line
                head += (maker_line(data_name, resolved["hash"]),)
        return render_toml_state(state, sub["label"], head), notes


#: the standard library and numpy, whose text a person's workspace does not hold (a change to them is a library the
#: plan calls changing, a limit WORKSPACE_RULES.md names)
_STANDARD_MODULES = frozenset(sys.stdlib_module_names) | {"numpy"}

#: the names the directory probe looks for beside the plan and in the shared header store: every standard name, which
#: a library may import, and the evaluator's own modules that it imports inside a function, after the plan's
#: directory is first on the path (plan_resolve._maybe_torch's torch, plan_eval's h5py and kerneltools, rsi_core).
#: test_plan_decl.py fails when the evaluator gains such an import this set does not hold.
_PROBED_NAMES = _STANDARD_MODULES | {"torch", "h5py", "rsi_core", "kerneltools", "lineinfo_split"}

#: the modules a Python plan may import and still have its conversion record it as the maker of its data: numpy and
#: plain computation modules of the standard library, none of which runs, loads or reads another file. Not sys, os,
#: builtins, io, inspect, asyncio, site, pydoc, doctest or a private module, which do or reach modules that do.
_MAKER_IMPORTS = frozenset({
    "__future__", "abc", "array", "base64", "binascii", "bisect", "cmath", "collections", "copy", "dataclasses",
    "decimal", "enum", "fractions", "functools", "hashlib", "heapq", "itertools", "math", "numbers", "numpy",
    "operator", "random", "re", "statistics", "string", "struct", "textwrap", "typing", "zlib"})

#: a name a plan's text may not say, as a name, an attribute, a part of an imported module's dotted name or a name an
#: import binds: what runs code or a program (__import__, exec, eval, os.system, os.popen, the exec and spawn families
#: of os), loads a native library (numpy's ctypeslib) or reads a file (open, and numpy's load and its family,
#: fromfile, genfromtxt, memmap, DataSource, NpzFile, fromtextfile and fromregex). A reader is refused even when it is
#: only named, as in ``ld = np.load``, which the rules' file-read pattern (space._READS_FILES) does not see.
_RUNS_BY_NAME = re.compile(r"__import__|__builtins__|exec\w*|eval|system|popen|ctypeslib|(?:posix_)?spawn\w*"
                           r"|open|load\w*|fromfile|genfromtxt|memmap|DataSource|NpzFile|fromtextfile|fromregex")


def _text_alone_draws(cfg: _OpConfig, sub: dict, resolved: dict, cur: Optional[str]) -> bool:
    """Whether the Python plan's text ``cur``, which the conversion reads and its save puts aside as ``.py.prev``, is
    all of the workspace's own code its evaluation ran, so the conversion may record it as the maker of the data it
    saves (launch/roots.py:maker_line). Only when ``cur`` is the evaluated text (its hash), the evaluation ran no
    header module and loaded no module from beside the plan (``modules_beside``, which plan_eval.evaluate records
    from what the import system loaded, or began to load, from there or a folder below, a module a library such as
    torch imports in place of its own, one whose import then fails and a namespace package's submodule included),
    every
    module the text imports is in :data:`_MAKER_IMPORTS`, by name and not with ``import *``,
    which binds names no reading of the text sees (``from numpy import *`` makes ``load`` a plain name), the text
    names nothing that runs code or a program or reads a file by name (:data:`_RUNS_BY_NAME`, and the builtin
    ``compile`` but not ``re.compile``), the text holds ``h5`` nowhere as a whole word, nor as a string constant
    or a keyword however it is spelled (``"h" "5"``, ``"h\\x35"``, a fullwidth h), so it binds no input or expected
    output to a file with the plan language's ``h5`` key, as a string, a keyword or a record's field
    (plan_resolve._load_h5_input reads it, and ``expected_ref`` names it), and nothing in the plan directory or
    the shared header store, which the evaluation imports from before the libraries (plan_eval._evaluate puts the
    plan's directory first on the path, and a header comes from either), carries a name in :data:`_PROBED_NAMES`, a
    standard module's or one the evaluator imports later, and both can be listed. Any other import, even of a module
    since taken away, may draw what a later text of that module draws, so the data stays. The check reads the forms
    a person writes without meaning to hide anything. Not seen: a text built to hide a loader (a name or key
    assembled with ``getattr`` or string joins at run time), a module off the list that a library on it imports
    from the libraries' own folders, and code beside the plan that runs without being imported as a module (a
    ``.pdbrc`` that ``breakpoint()`` reads, say). The complete cure, the evaluator recording everything it ran, is
    not built yet."""
    if (cur is None or resolved.get("hash") != plan_text_hash(cur) or resolved.get("header")
            or resolved.get("modules_beside")):
        return False
    if re.search(r"\bh5\b", cur):
        return False                            # the plan language's file binding, which the evaluation reads
    import ast
    from . import plan_header
    try:
        tree = ast.parse(cur)
    except (SyntaxError, ValueError):
        return False
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                return False                    # a relative import reads beside the plan
            if any(alias.name == "*" for alias in node.names):
                return False                    # a star import binds names no reading of the text sees
            names.add(node.module.split(".")[0])
        if (isinstance(node, ast.Constant) and node.value == "h5") or (isinstance(node, ast.keyword)
                                                                       and node.arg == "h5"):
            return False                        # the h5 key however it is spelled: the parsed tree joins and decodes
        if isinstance(node, ast.Attribute):
            if _RUNS_BY_NAME.fullmatch(node.attr):
                return False
        elif isinstance(node, (ast.Name, ast.Import, ast.ImportFrom)):
            said = ([node.id] if isinstance(node, ast.Name) else
                    [part for alias in node.names for part in (*alias.name.split("."), alias.asname) if part]
                    + (node.module.split(".") if isinstance(node, ast.ImportFrom) else []))
            if any(_RUNS_BY_NAME.fullmatch(word) or word == "compile" for word in said):
                return False
    if not names <= _MAKER_IMPORTS:
        return False
    for d in plan_header.eval_header_dirs(cfg, sub["dir"]):
        try:
            entries = os.listdir(d)
        except FileNotFoundError:
            continue                            # no folder there holds no module
        except OSError:
            return False                        # a folder that cannot be listed may hold one
        # a module, package, bytecode or extension of such a name there would be imported in place of the
        # library's, by the plan, by a library the plan imports or by the evaluator
        if any(e.split(".")[0] in _PROBED_NAMES for e in entries):
            return False
    return True


def _check_convertible(resolved: Optional[dict], why) -> None:
    """Refuse a python plan whose last evaluation cannot be rebuilt as a toml plan."""
    if resolved is None:
        raise _no_plan((why or "the python plan has no valid evaluation")
                       + " — a python plan converts from its last good evaluation: "
                         "save/re-evaluate it first, or regenerate a toml default instead")
    if (resolved.get("format") or "python") != "python":
        raise _no_plan(f"the last good evaluation is of a {resolved.get('format')} plan, not "
                       "this python file — save/re-evaluate the python plan first, then convert")
    multi = sorted(k for k in ("shapes", "task") if resolved.get(k))
    if multi:
        raise _no_plan(f"the python plan has {' and '.join(multi)}: its evaluation is one shape, "
                       "and a toml plan rebuilt from it would drop the rest — write the toml plan "
                       "by hand", code="plan_convert_task")


def _freeze_inputs(cfg: _OpConfig, sub: dict, h5: str, notes: list) -> Tuple[str, Optional[tuple]]:
    """Own this evaluation's exact H5 bytes without changing any earlier conversion's data: ``(data name, version)``,
    the version (plan_files._file_identity) of the inputs file whose bytes were frozen, None when it changed while
    they were read."""
    if not os.path.isfile(h5):
        raise _no_plan("the python plan's inputs.h5 is missing — re-evaluate it, then convert")
    try:
        with open(h5, "rb") as source:
            version = plan_files._file_identity(os.fstat(source.fileno()))
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            if plan_files._file_identity(os.fstat(source.fileno())) != version:
                version = None
        data_name = sub["stem"] + "." + digest + ".data.h5"
        data_path = os.path.join(sub["dir"], data_name)
        if os.path.exists(data_path):
            with open(data_path, "rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() != digest:
                    raise ValueError("the saved conversion's data changed; restore it before converting")
        else:
            with atomic_path(data_path, mode=0o644, fsync=False) as temporary:
                shutil.copyfile(h5, temporary)
                with open(temporary, "rb") as copied:
                    if hashlib.file_digest(copied, "sha256").hexdigest() != digest:
                        raise ValueError("the evaluated inputs changed while the conversion copied them")
    except Exception as e:     # noqa: BLE001 - h5py/OSError: say so, never half-write
        raise Refusal((500, {"ok": False, "stage": "persist",
                             "error": f"cannot freeze the plan's data: {e}"}))
    notes.append("materialized buffers frozen into " + data_name)
    return data_name, version
