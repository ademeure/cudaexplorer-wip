"""The capture verbs: trace (parts or block scope), ktime and sass-trace."""
from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import json
import math
import os
import pkgutil
import re
import shutil
import sys
import tempfile
import time
from typing import NamedTuple, Optional, Tuple

from . import cli, items, json_indent
from .stamps import utc_stamp
from .cli import _EXIT_INPUTS_DIFFER, _EXIT_NOTHING_PAIRED, _EXIT_PARTIAL, _dim, _kernel_out, _tdiff_exit


def _args_spec_of(text):
    if not text:
        return None
    if text.startswith("@"):
        with open(text[1:], encoding="utf-8") as f:
            spec = json.load(f)
    else:
        spec = json.loads(text)
    if isinstance(spec, list):
        for entry in spec:
            raw = entry.get("seed_bytes") if isinstance(entry, dict) else None
            if isinstance(raw, list):
                if any(type(v) is not int or not 0 <= v <= 255 for v in raw):
                    raise ValueError("seed_bytes must contain integers 0..255")
                entry["seed_bytes"] = bytes(raw)
    return spec


def _plan_geom(value, key: str, gpu_type, exec_side=None):
    if value is None:
        return None
    if key == "grid":
        from .launch.gpu import literal_grid_value
        value, why = literal_grid_value(value, gpu_type, exec_side)
        if why is not None:
            raise ValueError(f"the plan's grid: {why}")
    return ",".join(str(v) for v in value) if isinstance(value, (list, tuple)) else str(value)


def _launch_of(args, kernel: str, plan=None, gpu_type=None):
    from .sasspatch import _validate_launch
    wire = plan.wire if plan is not None else {}
    if plan is not None:
        if missing := [k for k in ("grid", "block") if getattr(args, k) is None and wire.get(k) is None]:
            raise ValueError(f"the plan names no {' and no '.join(missing)}, and the command line gives "
                             f"none: a CLI plan launch has no launch record to inherit from (a serve may), "
                             f"so set " + " and ".join(f"{k} = [x, y, z]" for k in missing)
                             + " in the plan, or pass " + " and ".join(f"--{k}" for k in missing))
    grid_v = args.grid if args.grid is not None else (_plan_geom(wire.get("grid"), "grid", gpu_type, wire.get("exec")) or "1")
    block_v = args.block if args.block is not None else (
        _plan_geom(wire.get("block"), "block", gpu_type) or "32")
    for label, value in (("grid", grid_v), ("block", block_v)):
        if not 1 <= len(str(value).split(",")) <= 3:
            raise ValueError(f"--{label} must contain one to three integers")
    grid, block = _dim(grid_v), _dim(block_v)
    launch = {"grid": list(grid), "block": list(block)}
    shmem = getattr(args, "shmem", None)
    if shmem is None:
        shmem = wire.get("shmem") or 0
    if shmem:
        try:
            launch["shmem"] = int(shmem)
        except (TypeError, ValueError):
            raise ValueError(f"the plan's shmem {shmem!r} is not a byte count") from None
    if "gpu_count" in wire:
        launch["gpu_count"] = wire["gpu_count"]
    if "multi_gpu" in wire:
        launch["multi_gpu"] = wire["multi_gpu"]
    if "exec" in wire:
        launch["exec"] = dict(wire["exec"])
    if getattr(args, "cooperative", False) or wire.get("cooperative"):
        launch["cooperative"] = True
    _validated, refusal = _validate_launch(launch, kernel)
    if refusal is not None:
        raise ValueError(f"invalid launch: {refusal.reason}")
    return grid, block, launch


def _plan_flag(args) -> str:
    """How a refusal names the plan: the flag, or the source's #plan comment."""
    return "--plan-file" if getattr(args, "plan_file", None) else "#plan"


def _has_plan(args, kernel: Optional[str] = None) -> bool:
    """Whether the verb runs under a plan: ``--plan-file``, or the kernel's in-file ``#plan`` block in
    its source (docs/PLAN_DEFINES.md §3), kept on ``args.infile_plan`` for the plan readers.
    PlanFileError for a block the scanner refuses."""
    from . import plan_eval, plan_file
    if "infile_plan" not in vars(args):
        args.infile_plan = plan_file.verb_infile_layer(vars(args), kernel)
        note = (plan_eval.stack_note(args.infile_plan, getattr(args, "kernel", None) or kernel or "the kernel",
                                     plan_file.note_explicit(getattr(args, "plan_file", None)))
                if args.infile_plan is not None else None)
        if note is not None:
            # what the blocks above the kernel's own give it, and what of theirs it leaves out, said once
            print(plan_eval.note_words(note), file=sys.stderr, flush=True)
    return bool(getattr(args, "plan_file", None)) or args.infile_plan is not None


def _launch_argument_refusal(args, launch_prefix: str) -> Optional[str]:
    plan = None
    from . import plan_file
    try:
        planned = _has_plan(args)
    except plan_file.PlanFileError as e:
        return f"#plan: {e}"
    if planned:
        from types import SimpleNamespace
        try:
            wire = plan_file.launch_geometry(args.plan_file, getattr(args, "shape", None),
                                             infile=args.infile_plan)
            plan_file.source_for(args.target, getattr(args, "source", None))
        except plan_file.PlanFileError as e:
            return f"{_plan_flag(args)}: {e}"
        g = wire.get("grid")
        if isinstance(g, list) and g and isinstance(g[0], str):
            wire["grid"] = [1, g[1], g[2]]
        plan = SimpleNamespace(wire=wire)
    try:
        _launch_of(args, args.kernel, plan)
    except ValueError as e:
        return _invalid_launch_words(e) if launch_prefix == "invalid launch: " else f"{launch_prefix}{e}"
    return None


def _invalid_launch_words(e) -> str:
    text = str(e)
    return text if text.startswith("invalid launch") else f"invalid launch: {text}"


def _ran_elsewhere(provenance, arch: str, capture: str, kept=()) -> Optional[str]:
    gpu = (provenance or {}).get("gpu") or {}
    dev = gpu.get("sm_arch")
    if not isinstance(dev, str) or not dev:
        return None
    from rsi_core.arches import canonical_arch
    if canonical_arch(dev, alias=True) == canonical_arch(str(arch), alias=True):
        return None
    return (f"the run reports its GPU as {gpu.get('device_name') or '?'} ({dev}), not the {arch} this "
            f"capture was built and planned for, so its numbers are not this cubin's on that GPU: pick the "
            f"boundary whose GPU is {arch} (--boundary), or rebuild with --arch {dev}; no capture was "
            f"written ({capture})"
            + (f", and the build's own output stays ({', '.join(kept)}): it describes the cubin built for "
               f"{arch}, not a run" if kept else ""))


def _plan_for(args, arch: str, verb: str):
    """ktime's and sass-trace's plan: ``(PlanLaunch, cubin path, None)``, or ``(None, None, exit
    code)`` once refused in its words. The fills only the worker draws that this run path carries as
    recipes (sasspatch._WORKER_RECIPE_INITS, rand) are left to the worker, as `kbox run` leaves
    them: drawn here they rode inline once per launch, and a storeless KernelBox refused step_soa's
    three launches at 118,720,794 bytes of request."""
    from . import plan_file
    from .sasspatch import _WORKER_RECIPE_INITS
    infile = getattr(args, "infile_plan", None)
    try:
        if args.plan_file:
            plan_file._require_toml(args.plan_file)
        src = plan_file.source_for(args.target, getattr(args, "source", None))
        cubin_path = cli._cubin_of(args.target, arch, args.out, args.include, cli.math_flags(args))
    except (plan_file.PlanFileError, RuntimeError) as e:
        print(f"{_plan_flag(args)}: {e}")
        return None, None, 2
    work = tempfile.mkdtemp(prefix="lis_plan.")
    try:
        plan = plan_file.evaluate(args.plan_file, kernel=args.kernel, source=src, workdir=work, arch=arch,
                                  cubin_path=cubin_path, includes=args.include, verb=verb,
                                  shape=getattr(args, "shape", None), infile=infile,
                                  recipe_data=_WORKER_RECIPE_INITS)
    except plan_file.PlanFileError as e:
        shutil.rmtree(work, ignore_errors=True)
        print(f"{_plan_flag(args)}: {e}")
        return None, None, 2
    print(f"[{verb.replace('_', '-')}] plan {plan_file.plan_label(args.plan_file, infile)}: launch and "
          "arguments from the plan (flags given here outrank it)")
    return plan, cubin_path, None


@contextlib.contextmanager
def _l2_scope(args, what: str):
    from . import mcp_exec
    _state, wire, note = mcp_exec.l2_start_request(getattr(args, "l2_start", None), what=what)
    if note:
        print(f"   note: {note}")
    with mcp_exec.l2_start_scope(wire):
        yield


class _TraceLaunch(NamedTuple):
    plan: object
    kw: dict
    grid: tuple
    block: tuple


def _traced_plan_launch(args, kernels: list, inc, *, source: Optional[str] = None, words=None):
    if len(kernels) != 1:
        print("--plan-file is one kernel's plan: name the kernel with "
              f"--kernel (this source has {', '.join(kernels) or 'none'})")
        return None, 2
    from . import plan_file
    infile = getattr(args, "infile_plan", None)
    work = tempfile.mkdtemp(prefix="lis_plan.")
    try:
        plan = plan_file.evaluate(args.plan_file, kernel=args.kernel or kernels[0], source=source or args.source,
                                  workdir=work, arch=args.arch, includes=inc, verb="trace",
                                  shape=getattr(args, "shape", None), infile=infile)
    except plan_file.PlanFileError as e:
        shutil.rmtree(work, ignore_errors=True)
        print(f"{_plan_flag(args)}: {str(e).replace(source, args.source) if source else e}")
        return None, 2
    if plan.wire.get("exec") is not None:
        # a trace builds its own run item, which cannot carry exec_side yet (as the serve's trace)
        shutil.rmtree(plan.cfg.workdir, ignore_errors=True)
        print(f"{_plan_flag(args)}: the plan's [exec] runs on one locality domain's SMs, and tracing runs on "
              "the whole GPU for now; take [exec] out of the plan to trace it (exec_side_trace)")
        return None, 2
    target = getattr(args, "_arch_target", None)
    gpu_type = (getattr(args, "gpu_type", None) or plan.wire.get("gpu_type")
                or (target.gpu_type if target else None))
    from .serve.run.trace import plan_trace_kwargs
    trace_kw = dict(plan_trace_kwargs(plan, gpu_type=gpu_type), gpu_type=gpu_type)
    if plan.wire.get("warp") is not None:
        trace_kw["warp"] = int(plan.wire["warp"])
    if plan.wire.get("warps") is not None:
        from . import warp_select
        trace_kw["warps"] = warp_select.parse(plan.wire["warps"])      # the plan checked its shape
    print(f"[trace] plan {plan_file.plan_label(args.plan_file, infile)}: launch and arguments from the plan "
          "(flags given here outrank it)")
    try:
        grid, block, _launch = _launch_of(args, kernels[0], plan, gpu_type)
    except ValueError as e:
        shutil.rmtree(plan.cfg.workdir, ignore_errors=True)
        print((words or _invalid_launch_words)(e))
        return None, 2
    trace_kw.update({key: _launch[key] for key in ("gpu_count", "multi_gpu") if key in _launch})
    return _TraceLaunch(plan, trace_kw, grid, block), None


def _traced_plan(args, kernels: list) -> Tuple[bool, Optional[int]]:
    """``(planned, exit code)``: whether a trace runs under a plan, ``--plan-file`` or the one traced
    kernel's #plan block in its source, which a ``--plan-file`` merges over. A block the scanner refuses
    is said, with exit code 2."""
    if len(kernels) != 1:
        return bool(getattr(args, "plan_file", None)), None
    from . import plan_file
    try:
        return _has_plan(args, kernels[0]), None
    except plan_file.PlanFileError as e:
        print(f"#plan: {e}")
        return False, 2


_BLOCK_TRACE_FLAGS = (("blocks", "--blocks"), ("no_marks", "--no-marks"), ("no_ops", "--no-ops"),
                      ("iters", "--iters"), ("lines", "--lines"),
                      ("no_reference", "--no-reference"), ("sb_scope", "--sb-scope"))


def _inline_trace_source(args) -> Optional[bytes]:
    """Return the bytes that need the inline compiler. A sibling kernel alone does not select it."""
    from .inline_sass import rewrite
    with open(args.source, "rb") as f:
        src = f.read()
    label = os.path.basename(args.source)
    if not rewrite.has_kscope_token(src, file_label=label):
        return None
    # The inline scanner sees even an invalid block inside #if 0. Only consult the
    # device preprocessor when a directive can have removed all the inline syntax.
    if re.search(rb"(?m)^\s*#\s*(?:if|define\s+__)", src):
        from .trace_scan import preprocessed_device_source
        with tempfile.TemporaryDirectory(prefix="trace-source.") as work:
            text, why = preprocessed_device_source(
                args.source, out=os.path.join(work, "k.cubin"), arch=args.arch,
                nvcc_flags=cli.math_flags(args), include_dirs=args.include)
        if why is None and not rewrite.has_kscope_token(text.encode(), file_label=label):
            return None
    if args.kernel:
        from .inline_sass.blocktrace import kernel_blocks
        from .entries import itanium_name
        held = kernel_blocks(src, itanium_name(args.kernel) or args.kernel, file_label=label)
        if held and not held.own and held.other_spans:
            # A helper may be inlined. Only ignore tokens inside another __global__ body.
            offsets = (i for token in rewrite.KSCOPE_TOKENS if token.encode() in src
                       for i in rewrite.code_token_offsets(src, file_label=label, token=token))
            if all(any(lo < i < hi for lo, hi in held.other_spans) for i in offsets):
                return None
    return src


def cmd_trace(args) -> int:
    scope = getattr(args, "scope", "parts")
    given = [flag for attr, flag in _BLOCK_TRACE_FLAGS if getattr(args, attr, None) not in (None, False)]
    if given and scope != "block":
        print(f"{', '.join(given)} belong(s) to the block-scoped trace: add --scope block "
              "(see the inline_sass topic in KernelScope MCP help)")
        return 2
    from .inline_sass.errors import InlineSassError
    try:
        src = _inline_trace_source(args) if scope is None else None
        if scope != "block" and src is None:
            return _cmd_trace_parts(args)
        if getattr(args, "l2_start", None) == "warm":
            print("--l2-start warm requires the normal kernel. A block trace builds only "
                  "instrumented twins. Use full-clean, full-dirty or none.")
            return 2
        with _l2_scope(args, "the CUDA trace"):
            return _cmd_trace_block(args, src)
    except InlineSassError as exc:
        print(f"trace refused ({exc.code}): {exc}", file=sys.stderr)
        return 2


def _trace_kernels(path, requested, inc, *, block=False):
    """Return the names to instrument and any exact launch symbol. The twin can contain several
    instantiations of one source definition, even when their launch dimensions are the same."""
    if block and requested and not requested.startswith("_Z"):
        # The block tracer checks a named kernel against the inline blocks itself.
        return [requested], {}
    from .gdb_validate import list_kernels
    available = list_kernels(path, includes=inc)
    if requested in available:
        return [requested], {}
    if not requested and available:
        return available, {}
    from .serve.run.kernel_source import TemplateDefs, pick_trace_kernel
    templates = TemplateDefs(path, includes=inc)
    if requested and requested.startswith("_Z"):
        name, refusal = pick_trace_kernel(requested, available, templates)
        if refusal is None:
            return [name], {"symbol": requested}
    names = sorted({n for n, _ in templates()})
    if names and (not requested or requested in names):
        print(f"Use --kernel with the exact mangled cubin symbol of one instantiation "
              f"of {requested or ', '.join(names)}. The SASS listing shows the symbols.")
    elif requested:
        print(f"kernel {requested!r} not found in {path}; available: "
              + (", ".join(available) if available else "(no __global__ kernels)"))
    else:
        print("no __global__ kernels found")
    return [], {}


def _cmd_trace_parts(args) -> int:
    # -I serves nvcc and libclang alike: without it a kernel defined in a header is "not found"
    inc = getattr(args, "include", None) or None
    kernels, selection = _trace_kernels(args.source, args.kernel, inc)
    if not kernels:
        return 2
    grid, block, launch = _dim(args.grid or "1"), _dim(args.block or "32"), None
    planned, rc = _traced_plan(args, kernels)
    if rc is not None:
        return rc
    if planned:
        launch, rc = _traced_plan_launch(args, kernels, inc)
        if rc is not None:
            return rc
        grid, block = launch.grid, launch.block
    try:
        with _l2_scope(args, "the CUDA trace"):
            from . import captures
            why = captures.cli_data_dir(args.out)
            if why is not None:
                print(f"cannot store the trace in --out: {why}")
                return 2
            kw = dict(launch.kw) if launch is not None else {"gpu_type": getattr(args, "gpu_type", None)}
            kw.update(selection)
            if getattr(args, "warp", None) is not None or "warp" not in kw:     # --warp outranks the plan's
                kw["warp"] = getattr(args, "warp", None) or 0
            # a set of warps: --warps, else the plan's trace.warps; either flag outranks the plan
            from . import warp_select
            asked = getattr(args, "warps", None)
            if asked is not None and getattr(args, "warp", None) is not None:
                print("error: give --warp (one global warp index, or -1 for all) or --warps (a set), not both")
                return 2
            try:
                # the flag's set, else the plan's (parsed with its launch), which --warp also outranks
                kw["warps"] = (warp_select.parse(asked) if asked is not None
                               else None if getattr(args, "warp", None) is not None else kw.get("warps"))
            except warp_select.WarpSelectError as e:
                print(f"error: --warps: {e}")
                return 2
            traced = [(k, _trace_kernel(args, k, inc, grid, block, kw)) for k in kernels]
            return 1 if any(entry is None for _, entry in traced) else 0
    finally:
        if launch is not None:
            shutil.rmtree(launch.plan.cfg.workdir, ignore_errors=True)


def _trace_kernel(args, k: str, inc, grid, block, kw) -> Optional[dict]:
    with items.heads.kernel_write(args.out, k, maker=True):
        from .trace import run_trace
        t = run_trace(args.source, k, arch=args.arch, grid=grid, block=block,
                      timeout=args.timeout, includes=inc, nvcc_flags=cli.math_flags(args), **kw)
        return _save_value_trace(args, k, t)


def _save_value_trace(args, k: str, t: Optional[dict]) -> Optional[dict]:
    from .trace import to_text
    if t is None:
        print(f"{k}: could not build driver", file=sys.stderr)
        return None
    if "error" in t:
        # a refusal's reason names the fix (a set of warps outside the launch, a broken
        # one_block_per_sm); a compile error's text is in stderr
        print(f"{k}: {t.get('reason') or t['error']}\n{t.get('stderr','')[:1500]}", file=sys.stderr)
        return None
    entry = _publish_cli_trace(args.out, k, f"{k}.trace.json", t)
    path = items.resolve(args.out, entry["file"])
    dl = "  [DEADLOCK — kernel did not finish]" if t.get("deadlock") else ""
    dc = t.get("device_cap") or {}
    print(f"{k}: {t['captured']} records, {len({r['tid'] for r in t['records']})} threads -> {path}"
          + ("  [OVERFLOW]" if t["overflow"] else "")
          + (f"  [DEVICE CAP dropped {'at least ' if dc.get('saturated') else ''}{dc.get('suppressed')} warp "
             f"firings]" if dc.get("truncated") else "") + dl)
    if args.text:
        print(to_text(t))
    return entry


def _publish_cli_trace(out: str, k: str, name: str, t: dict, **row) -> dict:
    """One trace the CLI made, as a capture in the data dir ``out`` -> its tindex row. The trace of
    the same file name replaces the older one, as it replaced its file and row."""
    from . import captures
    from .trace import capture_flags
    from .json_indent import json_sanitize
    body = json.dumps(json_sanitize(t)).encode()
    doc = captures.publish(out, captures.CAPTURE, captures.cli_id("ct_", name), captures.TRACE,
                           {name: body}, row={"kernel": k, "file": name, "records": t.get("captured"),
                                              "subexprs": len(t.get("subexprs") or []),
                                              **capture_flags(t), **row},
                           row_files={"file": name}, kernel=k, replace=True)
    return doc["meta"]["row"]


def _block_scope_warp(args, launch_kw: dict) -> Optional[str]:
    """A block trace records one warp: turn a set of one (``--warps``, else the plan's, which
    ``--warp`` outranks) into ``launch_kw["warp"]`` and drop the set -> a refusal's words, or None."""
    from . import mcp_trace, warp_select
    asked, plans = getattr(args, "warps", None), launch_kw.pop("warps", None)
    if asked is not None and args.warp is not None:
        return "error: give --warp (one global warp index, or -1 for all) or --warps (a set), not both"
    grid, block = launch_kw["grid"], launch_kw["block"]
    try:
        chosen = warp_select.parse(asked) if asked is not None else None if args.warp is not None else plans
        if chosen is not None:
            launch_kw["warp"] = chosen.one_warp(math.prod(grid), (math.prod(block) + 31) // 32)
        else:
            # The block probes select the warp before MCP sees the launch.
            mcp_trace._warp_selection(mcp_trace._TraceAsk(args.source, args.kernel, grid=grid, block=block,
                                                          warp=launch_kw["warp"]))
    except mcp_trace.TraceRefused as e:
        return str(e)
    except warp_select.WarpSelectError as e:
        whose = "--warps" if asked is not None else "the plan's trace.warps"
        return f"error: {whose}: {e}"
    return None


def _plan_file_sass_values(path: Optional[str], infile=None, shape=None):
    """The merged plan's #NAME values for every kernel the twin patches (docs/PLAN_DEFINES.md §4)."""
    from . import plan_eval, plan_file
    from .plan_defines import read_plan_defines
    try:
        defines = read_plan_defines(plan_file._shape_state(path, shape, infile))
    except (OSError, UnicodeDecodeError, plan_file.PlanFileError, plan_eval.PlanError) as e:
        return None, f"{'--plan-file' if path else '#plan'}: {e}"
    values = {**defines.cpp, **defines.sass}
    return ({None: values} if values else None), None


def _cmd_trace_block(args, src: Optional[bytes] = None) -> int:
    opts, why = _block_trace_request(args)
    if why is not None:
        print(why)
        return 2
    if src is None:
        with open(args.source, "rb") as f:
            src = f.read()
    else:
        # Default trace asks for one capture. Only an explicit --scope block asks for a diff.
        print("[trace] inline code uses the block tracer. Use --scope block to compare both sides.")
        opts["reference"] = False
    label = os.path.basename(args.source)
    inc = [os.path.dirname(os.path.abspath(args.source))] + list(args.include or [])
    from .inline_sass.rewrite import rewrite_source
    launch_kw = {"grid": _dim(args.grid or "1"), "block": _dim(args.block or "32"),
                 "gpu_type": getattr(args, "gpu_type", None),
                 "smem": 0, "warp": 0 if args.warp is None else args.warp}
    with contextlib.ExitStack() as stack:
        td = stack.enter_context(tempfile.TemporaryDirectory(prefix="blocktrace-parse."))
        twin = os.path.join(td, label if label.endswith(".cu") else label + ".cu")
        with open(twin, "wb") as f:
            rewritten = rewrite_source(src, file_label=label)
            f.write(rewritten.marked)
        kernels, selection = _trace_kernels(twin, args.kernel, inc, block=True)
        if not kernels:
            return 2
        if getattr(args, "scope", "block") is None and len(kernels) > 1:
            print("This file has multiple kernels and inline code. Choose one with --kernel.")
            return 2
        launch_kw.update(selection)
        planned, rc = _traced_plan(args, kernels)
        if rc is not None:
            return rc
        if planned:
            launch, rc = _traced_plan_launch(args, kernels, inc, source=twin, words=str)
            if rc is not None:
                return rc
            stack.callback(shutil.rmtree, launch.plan.cfg.workdir, ignore_errors=True)
            launch_kw.update(launch.kw, grid=launch.grid, block=launch.block)
            if args.warp is not None:
                launch_kw["warp"] = args.warp
            sass_values, why = _plan_file_sass_values(args.plan_file, args.infile_plan, getattr(args, "shape", None))
            if why is not None:
                print(why)
                return 2
            if sass_values:
                from .inline_sass.conditionals import conditions_reading
                for name, line in conditions_reading(rewritten.manifest.blocks, sass_values[None]).items():
                    where = "--plan-file" if args.plan_file else "#plan block"
                    if args.plan_file and args.infile_plan:
                        where = "merged plan (--plan-file and #plan block)"
                    print(f"{label} line {line}: the condition names {name}, which the {where} sets, "
                          "but a block trace compiles with none of the plan's defines.")
                    return 2
                launch_kw["sass_values"] = sass_values
        why = _block_scope_warp(args, launch_kw)
        if why is not None:
            print(why)
            return 2
        from . import captures
        why = captures.cli_data_dir(args.out)
        if why is not None:
            print(f"cannot store the block trace in --out: {why}")
            return 2
        # the person's own headers sit beside the source, though the trace parses a copy elsewhere
        codes = [_block_trace_kernel(args, k, src, label, inc, opts, launch_kw, skip_empty=not args.kernel,
                                     project_dir=os.path.dirname(os.path.abspath(args.source)))
                 for k in kernels]
        codes = [c for c in codes if c != _SKIPPED]
        if not codes:
            print("no kernel of this file holds a block or a __trace__ call to trace")
            return 2
        if None in codes or 2 in codes:
            return 2
        return next((c for c in (1, _EXIT_INPUTS_DIFFER, _EXIT_NOTHING_PAIRED, _EXIT_PARTIAL)
                     if c in codes), 0)


def _block_trace_request(args):
    from .serve.blocktrace_ops import validate_request
    body = {"scope": "block"}
    try:
        if args.blocks is not None:
            body["blocks"] = [int(x) for x in str(args.blocks).split(",") if x.strip()]
    except ValueError:
        return None, f"--blocks takes block ids 0,1,... (source order), not {args.blocks!r}"
    if args.no_marks:
        body["marks"] = False
    if args.iters is not None:
        body["iters"] = args.iters
    if args.no_ops:
        body["ops"] = False
    if getattr(args, "lines", None):
        try:
            first, last = (int(x) for x in str(args.lines).split("-"))
        except ValueError:
            return None, f"--lines takes FIRST-LAST source lines, like 12-40, not {args.lines!r}"
        body["lines"] = [first, last]
    if args.no_reference:
        body["reference"] = False
    if args.sb_scope:
        body["sb_scope"] = args.sb_scope
    opts, bad = validate_request(body)
    return (None, bad[1]["error"]) if bad is not None else (opts, None)


# a kernel the all-kernels loop passes over: it holds nothing of the selection
_SKIPPED = -1
_NOTHING_HERE = ("no_points", "block_in_other_kernel")


def _block_trace_kernel(args, k, src, label, inc, opts, launch_kw,
                        skip_empty: bool = False, project_dir: Optional[str] = None) -> Optional[int]:
    if any(key in launch_kw for key in ("gpu_count", "multi_gpu")):
        print("block tracing does not yet support GPU selection; use source tracing")
        return 2
    if "launch_attrs" in launch_kw:
        print(f"block tracing cannot apply {sorted(launch_kw['launch_attrs'])} (block_trace_launch_attrs)")
        return 2
    from .inline_sass import blocktrace
    from .inline_sass.errors import InlineSassError
    from .trace import to_text
    if skip_empty and opts["blocks"]:
        # every kernel gets the selection: each traces the selected blocks no other kernel writes
        try:
            held = blocktrace.kernel_blocks(src, k, file_label=label)
        except InlineSassError:
            held = None                 # the trace refuses the same text in its own words
        if held is not None:
            mine = [b for b in opts["blocks"] if b not in held.others]
            if not mine:
                print(f"{k}: skipped: the selected blocks are in other kernels")
                return _SKIPPED
            opts = dict(opts, blocks=mine)
    with items.heads.kernel_write(args.out, k, maker=True):
        with tempfile.TemporaryDirectory(prefix="blocktrace.") as work:
            bt = blocktrace.run_block_trace(src, k, arch=args.arch, file_label=label, workdir=work,
                                            timeout=args.timeout, nvcc_flags=cli.math_flags(args),
                                            includes=inc, blocks=opts["blocks"],
                                            marks=opts["marks"], iters=opts["iters"], reference=opts["reference"],
                                            sb_scope=opts["sb_scope"], ops=opts.get("ops", True),
                                            lines=tuple(opts["lines"]) if opts.get("lines") else None,
                                            project_dir=project_dir,
                                            **launch_kw)
        if not bt.get("ok") and skip_empty and bt.get("stage") == "plan" \
                and bt.get("code") in _NOTHING_HERE:
            print(f"{k}: skipped: {bt.get('error')}")
            return _SKIPPED
        if not bt.get("ok"):
            print(f"{k}: block trace refused at {bt.get('stage')}"
                  + (f" ({bt['code']})" if bt.get("code") else "")
                  + (f" [{bt['side']} side]" if bt.get("side") else "")
                  + f": {bt.get('error')}" + (f"\n  hint: {bt['hint']}" if bt.get("hint") else ""))
            return None
        from .json_indent import json_sanitize
        # A default trace publishes a single value capture. Only explicit block traces have
        # separate side files for a comparison.
        single = getattr(args, "scope", "block") is None
        sides = {}
        for side in ("sass", "ref"):
            t = bt.get(side)
            if not isinstance(t, dict):
                continue
            t["block_trace"] = {"side": side, "file": bt.get("file"),
                                "blocks": bt.get("traced_blocks"), "capture": bt.get("capture")}
            # MCP receives -1 because the probes already gate the selected warp.
            warp = (bt.get("capture") or {}).get("warp", -1)
            if warp >= 0:
                t.setdefault("warp", {})["selected"] = warp
            if not single:
                sides[side] = (f"{k}.block-{side}.trace.json", json.dumps(json_sanitize(t)).encode())
        build = bt.get("sass_build") or {}
        print(f"{k}: traced block(s) {bt.get('traced_blocks')} of {bt.get('blocks')}, "
              f"{len(bt.get('points') or [])} point(s); SASS side "
              + (f"patched at sb_scope {build.get('sb_scope')}"
                 + (" (escalated)" if build.get("escalated") else "") if build.get("patched")
                 else "compiled (no __sass__ block)") + f"; {bt.get('elapsed_ms')} ms")
        for t in bt.get("truncated") or []:
            print(f"   truncated: {t}")
        for w in bt.get("warnings") or []:
            print(f"   warning: {w}")
        if single:
            return 0 if _save_value_trace(args, k, bt.get("sass")) is not None else None
        # a block with no reference was not compared, which is no pass (D7): exit as nothing paired, unless the
        # caller asked for no reference
        code = 0 if args.no_reference else _EXIT_NOTHING_PAIRED
        diff = bt.get("diff")
        if isinstance(diff, dict):
            code, files = _block_trace_diff(args, k, bt, diff, sides)
        else:
            files = _publish_block_sides(args.out, k, sides)
            why = (bt.get("reference") or {}).get("why")
            print("   no reference side, no diff" + (f": {why}" if why else ""))
            if args.text and isinstance(bt.get("sass"), dict):
                print(to_text(bt["sass"]))
        for side, name in files.items():
            print(f"   {side} trace -> {items.resolve(args.out, name)}")
        return code


def _block_trace_diff(args, k, bt, diff, sides) -> Tuple[int, dict]:
    """The block trace's diff, with its two sides inside it, as a tdiff compare item ->
    ``(exit code, {side: its file's reference})``."""
    from . import captures
    from .trace import to_text_diff
    from .json_indent import json_sanitize
    s = diff.get("summary") or {}
    name = f"{k}.block.tdiff.json"
    body = json.dumps(json_sanitize(diff), separators=(",", ":"), allow_nan=False).encode()
    keys = {"sass": "a_file", "ref": "b_file"}
    row = captures.publish_tdiff(args.out, name, body, {
        "name": f"{k} — SASS vs else reference", "a": k, "b": k, "kind": "block_trace",
        "kernel": k, "blocks": bt.get("traced_blocks"), "a_file": None, "b_file": None,
        **{key: s.get(key) for key in ("identical", "complete", "partial", "inputs", "threads_diverged")},
        "first_line": (s.get("first_diff") or {}).get("line"), "verdict": s.get("verdict"),
        "created_at": utc_stamp()}, kernel=k,
        sides={keys[side]: f for side, f in sides.items()})
    code = _tdiff_exit(s)
    print(f"   {_block_trace_verdict(s)}")
    print(f"   -> {items.resolve(args.out, row['file'])}")
    if args.text:
        print(to_text_diff(diff))
    return code, {side: row[keys[side]] for side in sides}


def _publish_block_sides(out: str, k: str, sides: dict) -> dict:
    """A block trace's sides when it has no diff, as one capture of the kernel that no view lists
    -> ``{side: its file's reference}``; the next block trace of the kernel replaces it."""
    from . import captures
    if not sides:
        return {}
    iid = captures.cli_id("cb_", k)
    captures.publish(out, captures.CAPTURE, iid, captures.BLOCK_SIDES,
                     dict(sides.values()), kernel=k, replace=True)
    return {side: items.ref(captures.CAPTURE, iid, name) for side, (name, _b) in sides.items()}


def _block_trace_verdict(s: dict) -> str:
    fd = s.get("first_diff")
    if (s.get("inputs") or {}).get("same") is False:
        return f"INPUTS DIFFER: {(s.get('inputs') or {}).get('note')}; no verdict"
    if s.get("n_compared") == 0 and s.get("n_paired") and not s.get("exit_moved"):
        from .trace import nothing_compared_words
        return f"NOTHING COMPARED: {nothing_compared_words(s)}; no verdict"
    if s.get("n_compared") == 0 and not s.get("exit_moved"):
        return "NOTHING PAIRED: no SASS record has an else partner; no verdict"
    if (s.get("verdict") or {}).get("reason") == "partly_paired":
        return f"NOT COMPARED: {s['verdict']['text'].split(': ', 1)[-1]}; no verdict"
    if s.get("identical"):
        return (f"IDENTICAL: {s.get('threads_compared')} thread(s), {s.get('n_compared')} record(s) compared"
                + ("" if s.get("complete", True)
                   else " (over the captured firings only: a side dropped some)"))
    if fd:
        return (f"DIFFERS: first at thread {fd.get('tid')}, line {fd.get('line')} `{fd.get('text')}`: SASS "
                f"{fd.get('a_value')!r} vs else {fd.get('b_value')!r}; {s.get('threads_diverged')} of "
                f"{s.get('threads_compared')} thread(s) diverge")
    if (s.get("verdict") or {}).get("reason") in ("trips", "exits"):
        return f"DIFFERS: {s['verdict']['text'].split(': ', 1)[-1]}"
    return (f"DIFFERS in structure: {s.get('a_only')} SASS-only and {s.get('b_only')} else-only record(s)")


_KTIME_GPU = {"sm_75": "T4", "sm_80": "A100-40GB", "sm_89": "L4", "sm_90a": "H100",
              "sm_100a": "B200", "sm_103a": "B300", "sm_120a": "RTX-PRO-6000"}


class _Exit(Exception):
    def __init__(self, code: int, words: Optional[str] = None):
        super().__init__(words)
        self.code, self.words = code, words

    def emit(self) -> int:
        if self.words is not None:
            print(self.words)
        return self.code


class _Capture:
    # one ktime or sass-trace request as it resolves: GPU, plan, launch, args and cubin
    stage, grid, block, cubin = "plan", (), (), b""
    arch = gpu_type = plan = cubin_path = kernel_sym = args_spec = arg_names = None
    # False while gpu_type is only the arch's usual GPU (_KTIME_GPU), which says nothing of the SMs
    gpu_type_named = False
    # sass-trace: the bytes it builds from and launches (``cubin`` with the plan's cluster in them when it
    # declares none), and that cluster when it was put there
    traced, cluster_injected = b"", None

    def __init__(self, args, verb: str):
        self.args, self.verb, self.launch = args, verb, {}

    def request(self) -> None:
        args = self.args
        if not args.kernel:
            raise _Exit(2, "--kernel is required: the kernel SYMBOL as it appears in the "
                           "cubin (extern \"C\" name, or the mangled name)")
        try:
            self.args_spec = _args_spec_of(args.args)
        except (OSError, ValueError) as e:
            raise _Exit(2, "--args needs a JSON list or @file of run_cubin@1 args_spec "
                           f"entries: {e}") from None

    def target(self, launch_prefix: str, refusal, timeout_given: bool) -> None:
        from .ktime.model import KTIME_ARCHES
        args = self.args
        if (why := _launch_argument_refusal(args, launch_prefix)) is not None:
            raise _Exit(2, why)
        self.arch = args.arch
        target = getattr(args, "_arch_target", None)
        if (target is not None and target.source not in ("flag", "cubin") and self.arch not in KTIME_ARCHES):
            from . import arch_resolve
            raise refusal(arch_resolve.arch_refusal(target, self.verb.replace("_", "-"), KTIME_ARCHES))
        named = args.gpu_type or (target.gpu_type if target else None)
        self.gpu_type, self.gpu_type_named = named or _KTIME_GPU.get(self.arch), bool(named)
        if not args.plan_file and getattr(args, "infile_plan", None) is None:
            return
        plan, cubin_path, rc = _plan_for(args, self.arch, self.verb)
        if rc is not None:
            raise _Exit(rc)
        self.plan, self.cubin_path = plan, cubin_path
        if not args.gpu_type and plan.wire.get("gpu_type"):
            self.gpu_type, self.gpu_type_named = plan.wire["gpu_type"], True
        if not timeout_given and plan.wire.get("timeout") is not None:
            args.timeout = float(plan.wire["timeout"])

    def drop_plan(self) -> None:
        if self.plan is not None:
            shutil.rmtree(self.plan.cfg.workdir, ignore_errors=True)

    def bind_args(self) -> None:
        from .mcp_exec import quant_spec_refusal
        from .sasspatch import _validate_args_spec
        args = self.args
        self.kernel_sym = args.kernel
        if self.plan is not None:
            from . import plan_file
            try:
                try:
                    (g0, g1, g2), (b0, b1, b2) = self.grid, self.block
                    self.kernel_sym, self.args_spec = plan_file.args_spec(
                        self.plan, nthreads=g0 * g1 * g2 * b0 * b1 * b2, verb=self.verb)
                finally:
                    shutil.rmtree(self.plan.cfg.workdir, ignore_errors=True)
            except plan_file.PlanFileError as e:
                raise _Exit(2, f"--plan-file: {e}") from None
            if self.kernel_sym != args.kernel:
                print(f"   --kernel {args.kernel!r} is the cubin symbol {self.kernel_sym!r}: the capture "
                      "works on that symbol")
            for n in dict.fromkeys(self.plan.notes):
                print(f"   plan note: {n}")
            names = [None] * len(self.args_spec or ())
            for r in (getattr(self.plan, "resolved", None) or {}).get("args") or ():
                try:
                    pi = int(r.get("param"))
                except (TypeError, ValueError, AttributeError):
                    continue
                if 0 <= pi < len(names) and r.get("name"):
                    names[pi] = str(r["name"])
            self.arg_names = names if any(names) else None
        if self.args_spec is None:
            return
        refusal = _validate_args_spec(self.args_spec, args.kernel)
        reason = refusal.reason if refusal else quant_spec_refusal(self.args_spec)
        if reason:
            raise _Exit(2, f"invalid {'--plan-file' if self.plan else '--args'}: {reason}")

    def load_cubin(self) -> None:
        from . import operation_budget as budget_clock
        args = self.args
        if not (args.plan_only or args.build_only):
            if self.args_spec is None:
                raise _Exit(2, "--args is required to run (or --plan-file K.TOML): a JSON "
                               "list of run_cubin@1 args_spec entries")
            if not self.gpu_type:
                raise _Exit(2, f"--gpu-type is required for {self.arch}")
        if self.cubin_path is None:
            try:
                self.cubin_path = cli._cubin_of(args.target, self.arch, args.out, args.include,
                                                cli.math_flags(args))
            except RuntimeError as e:
                raise _Exit(2, str(e)) from None
        budget_clock.left()
        with open(self.cubin_path, "rb") as f:
            self.cubin = f.read()

    def kept_outputs(self, plan_path: str) -> list:
        return [plan_path] + ([self.cubin_path] if self.cubin_path != self.args.target else [])

    def identity(self) -> dict:
        return {"cubin_sha256": hashlib.sha256(self.cubin).hexdigest(), "measured_version_id": None}


def _remove_stale(*paths) -> None:
    for own in paths:
        if own:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(own)


def _refused(args, verb: str, stage: str, e, unavailable: bool = False, detail: bool = False) -> int:
    # default=str only ever reaches a ktime refusal's detail: every other field is a plain string
    if unavailable:
        print(f"{verb} unavailable: {e}", file=sys.stderr)
    else:
        print(f"{verb} {stage} refused ({e.code}): {e}")
    if args.error_file:
        more = getattr(e, "detail", None) if detail else None
        record = {"schema": f"kernelscope/{verb.replace('-', '')}_error@1",
                  "code": "unavailable" if unavailable else e.code, "stage": stage, "message": str(e),
                  **({"detail": more} if more else {})}
        cli._write_json_atomic(args.error_file, lambda f: json.dump(record, f, default=str))
    return 3


_KTIME_POLICY_ECHO = ("exit_yield", "homes", "latency", "timebase", "wait_shape", "capture_mode",
                      "store_width", "store_cache", "register_mode", "ur_capture", "max_registers",
                      "ring_storage", "ring_scope")

_POINTS_SHAPE = '{"force":[],"skip":[],"kinds":[],"classes":[],"anchors":{}}'
_WARPS_SHAPE = ('{"ctas":[lo,hi],"smids":[lo,hi],"early":M,"late":N,'
                '"unit":"warp|cta","by":"entry|exit","max_warps":N}')


def _vouch_scoped(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        from .ktime import pristine
        return pristine.request_scoped(fn)(*a, **k)
    return wrapper


def _ktime_preload() -> None:
    """Load what a ktime capture imports, before its stage clock starts, so no stage's wall time
    carries a KernelScope import: the driver and runner, every module a build reads through, the
    dual capture's SASS-trace emitter, the digest and views the merging stage writes with, a
    ``--plan-file`` capture's plan reader and the launch arithmetic it resolves through (the
    serve's run package loaded most of these as a side effect until launch/gpu.py took over the plan's
    grid sizing and the refusals), and the serve helpers the capture calls
    (plan_wire and h5_ops, the refusals and the lens), and the compiler choice every build consults
    (nvrtc_path).  A serve helper loads only its own imports, never the web server
    (serve/__init__.py), and tests/test_serve_lazy_import.py counts what this loads and runs
    the verb to prove nothing is imported later.  Some of the kerneltools library (KernelBox's
    shared code, which step 1b moved there) loads with these modules, and the run imports its
    workflow_pool where it takes its tool chain (ktime.memo.run_toolchain), before any stage; the
    scheduler engine is still first imported inside the plan stage, as it was when the preload
    was the whole server."""
    from . import ktime_db, ktime_digest, ktime_warps, pipemodel  # noqa: F401
    from .ktime import driver, memo, runner  # noqa: F401
    from .sasstrace import driver as _sasstrace_driver, emit  # noqa: F401
    from . import catalog_heads, entries, nvrtc_path, plan_file, plan_launch, plan_resolve, plan_task, trace, versions  # noqa: F401
    from .launch import (args as _launch_args, entry as _launch_entry, gpu as _launch_gpu,  # noqa: F401
                         layers as _launch_layers, records as _launch_records)
    from . import ktime_lens  # noqa: F401
    # a capture that parses its source (a --plan-file capture's, in its plan stage) leaves the build's scratch out of
    # the parse's memo key by the names verify hands out (entries._ast_scratch), so verify loads here
    from . import verify  # noqa: F401
    from .serve import h5_ops, ktime_refusals, plan_wire  # noqa: F401
    # every ktime module, and the decode, schedule, flow, ABI and row-ledger modules a build reads
    # through: a speed list only, since the build memo names the code by everything it loaded
    from . import ktime as _ktime
    names = [f"{_ktime.__name__}.{m.name}" for m in pkgutil.iter_modules(_ktime.__path__)]
    # and every driver module, which the build's code identity (driver/records.py) imports inside
    # a stage: driver/__init__.py names most, not all (modepick)
    names += [f"{driver.__name__}.{m.name}" for m in pkgutil.iter_modules(driver.__path__)]
    names += [f"{__package__}.{m}" for m in (
        "inline_sass.regflow_edge", "inline_sass.matcher", "inline_sass.patch",
        "inline_sass.hidden_desc", "inline_sass.sched_diagnosis", "inline_sass.sweep",
        "schedule", "sassflow", "abi",
        "serve.shard_patches", "nvtools", "sasstrace.regs", "sasstrace.slots")]
    try:
        for name in sorted(names):
            importlib.import_module(name)
    except Exception:  # noqa: BLE001 - the build meets the same failure and refuses by name
        pass


@_vouch_scoped
def cmd_ktime(args) -> int:
    from . import operation_budget as budget_clock, stages
    from .ktime import memo
    from .ktime.model import KtimeError
    from .ktime.plan import KtimeUnavailable
    _ktime_preload()
    hang_mode = getattr(args, "capture_mode", None) == "hang"
    timeout_given = getattr(args, "timeout", None) is not None
    if not timeout_given:
        from .ktime.hang import DEFAULT_TIMEOUT_S
        args.timeout = DEFAULT_TIMEOUT_S if hang_mode else 120.0
    if getattr(args, "register_mode", None) is None:
        args.register_mode = "lower-occupancy" if hang_mode else "same-waves"
    stages.reset("ktime")
    if not (args.plan_only or args.build_only):
        from . import kbox_client
        kbox_client.prewarm_boundary_behind()   # the boundary's session and probe beside the build
    verbose = bool(getattr(args, "verbose", False))
    if verbose:
        stages.set_sink(_ktime_stage_line)
    _remove_stale(args.error_file, getattr(args, "summary_file", None))
    try:
        deadline = budget_clock.after(args.total_timeout)
        if args.deadline is not None:
            if not math.isfinite(args.deadline):
                raise ValueError("--deadline must be a finite absolute monotonic time")
            deadline = args.deadline if deadline is None else min(deadline, args.deadline)
    except ValueError as e:
        print(f"invalid ktime budget: {e}")
        return 2
    cap = _Capture(args, "ktime")
    try:
        from .ktime.driver.validate import validate_loops
        validate_loops(args.loops)  # D8: a removed mode refuses by name before any build
        with budget_clock.scope(deadline, group_owned=(
                os.environ.get("KSCOPE_KTIME_GROUP_OWNED") == "1"
                and os.getpgrp() == os.getpid())), memo.run_toolchain():
            try:
                return _ktime_capture(cap, args, timeout_given, verbose)
            except KtimeError as ring:
                # As the serve does (serve/ktime_ops.py _ring_to_direct): a ring that no scoreboard
                # can serve runs as direct capture, and says so. Where direct capture cannot be
                # built either, the ring's own refusal stands and names what direct capture met.
                from .ktime import driver as _driver
                fell = _driver.ring_fallback(
                    ring.code, ring.detail, args.capture_mode, args.loops,
                    args.latency if getattr(args, "latency_named", False) else None)
                if fell is None:
                    raise
                print(f"[ktime] {fell['words']} {fell['detail']}")
                for key, value in fell["request"].items():
                    setattr(args, key, value)
                args.capture_fallback = {k: fell[k] for k in ("asked", "words", "detail")}
                cap = _Capture(args, "ktime")
                try:
                    return _ktime_capture(cap, args, timeout_given, verbose)
                except KtimeError as direct:
                    if cap.stage == "run":
                        raise
                    ring.detail = dict(ring.detail or {}, direct_capture={
                        "code": direct.code, "error": str(direct)})
                    raise ring from None
    except _Exit as e:
        return e.emit()
    except (KtimeError, budget_clock.ToolFailure) as e:
        return _refused(args, "ktime", cap.stage, e, detail=True)
    except KtimeUnavailable as e:
        return _refused(args, "ktime", cap.stage, e, unavailable=True)


def _ktime_stage_line(ev) -> None:
    sub = f": {ev['sub']}" if ev.get("sub") else ""
    print(f"[ktime] {ev['stage']}{sub}  (t={ev['elapsed_ms'] / 1000.0:.1f} s)", file=sys.stderr, flush=True)


def _show_timings(timings, verbose: bool) -> None:
    from . import stages
    if verbose and (lines := stages.phase_lines(timings)):
        print("   stage breakdown:")
        for line in lines:
            print(line)
    if compact := stages.compact(timings):
        print(f"   stage wall ms: {json.dumps(compact)}")


def _show_notes(label: str, notes: list, shown: list, details: str) -> None:
    for n in shown:
        print(f"   {label}: {n}")
    if len(notes) > len(shown):
        print(f"   {len(notes) - len(shown)} more distinct {label}s; {details}")


def _show_plan_warnings(warnings: list, details: str) -> None:
    """A plan's or build's warnings: the last three, and the loops fallback's note wherever it
    sits, so the terminal always says when 'immediate' was asked and 'last' planned."""
    from .ktime.driver.planner import LAST_INSTEAD
    warnings = list(dict.fromkeys(warnings))
    shown = warnings[-3:]
    shown = [w for w in warnings if w.startswith(LAST_INSTEAD) and w not in shown] + shown
    _show_notes("warning", warnings, shown, details)


def _ktime_num_sms(cap: _Capture, given):
    """The SM count the plan counts waves with (register_mode 'same-waves') and the cooperative
    residency proof uses: ``--num-sms``, else the GPU catalog's count for a GPU type that was
    named (--gpu-type, the boundary's or the plan's; never the arch's usual GPU, whose count can
    be another board's), as the serve reads it (serve.ktime_ops._gpu_sm_count). Under the plan's
    [exec] the launch runs on one locality domain and only that domain's measured count proves
    anything; a cooperative launch whose domain count is unknown refuses, as the serve does."""
    from .launch.gpu import num_sms_for
    ex = cap.launch.get("exec")
    if ex is None:
        if given is not None or not cap.gpu_type_named:
            return given
        return num_sms_for(cap.gpu_type)[0]
    n, why = num_sms_for(cap.gpu_type, exec_side=ex, residency=True)
    if n is None and cap.launch.get("cooperative"):
        raise _Exit(2, f"--plan-file: {why}")
    if given is not None and n is not None and given != n:
        print(f"   note: the plan's [exec] runs on one locality domain, so the residency proof uses "
              f"its {n} SMs, not --num-sms {given}", file=sys.stderr)
    return n


def _ktime_capture(cap: _Capture, args, timeout_given: bool, verbose: bool) -> int:
    from . import operation_budget as budget_clock
    from .ktime import check as _kcheck, driver as _driver, gpu_state as _gpu_state, schedule as _schedule
    from .ktime.model import KtimeError
    # as the serve does (serve/ktime_request.py direct_request): a direct or hang capture that
    # names no --readback-bytes runs under the most one dispatch may bring back
    named = args.readback_bytes
    args.readback_bytes = _kcheck.direct_budget(getattr(args, "capture_mode", None), named)
    args.budget_raised = args.readback_bytes != named
    max_registers = _driver.validate_max_registers(args.max_registers)
    gstate = _gpu_state.validate(getattr(args, "gpu_state", None), getattr(args, "gpu_state_ms", None))
    if getattr(args, "capture_mode", None) == "hang":
        _gpu_state.hang_refusal(gstate)
    cap.request()
    points_sel = _ktime_points(args)
    try:
        warps_sel = json.loads(args.warps) if args.warps else None
    except ValueError as e:
        raise _Exit(2, f"--warps must be a JSON object {_WARPS_SHAPE}: {e}") from None
    cap.target("invalid launch: ", lambda words: KtimeError("ktime_arch", words), timeout_given)
    try:
        cap.grid, cap.block, cap.launch = _launch_of(args, args.kernel, cap.plan, cap.gpu_type)
    except ValueError as e:
        cap.drop_plan()
        raise _Exit(2, _invalid_launch_words(e)) from None
    cap.bind_args()
    cap.load_cubin()
    # pristine provenance vouches for exact bytes: a source compiled here, or a cubin the caller vouches for
    if str(args.target).lower().endswith(".cu") or getattr(args, "pristine_cubin", False):
        from .ktime import pristine as _pristine
        _pristine.vouch(cap.cubin)
    os.makedirs(args.out, exist_ok=True)
    num_sms = _ktime_num_sms(cap, args.num_sms)
    # --quick skips the duration control build
    planning = dict(arch=cap.arch, grid=cap.grid, block=cap.block,
                    settle_ns=_driver.settle_default(args.persistent, args.capture_mode),
                    wait_shape=args.wait_shape, loops=args.loops, exit_yield=args.exit_yield,
                    store_cache=args.store_cache, store_width=args.store_width,
                    capture_mode=args.capture_mode, log_overflow=getattr(args, "log_overflow", "ring"),
                    log_k=getattr(args, "log_k", None),
                    max_shards=args.max_shards, points=points_sel, quick=args.quick, warps=warps_sel,
                    max_registers=max_registers, duration=not args.quick, register_mode=args.register_mode,
                    homes=args.homes, ur_capture=args.ur_capture, shmem=int(cap.launch.get("shmem") or 0),
                    ring_bytes=(int(args.ring_bytes) if args.ring_bytes is not None else None),
                    ring_storage=getattr(args, "ring_storage", "smem"),
                    ring_scope=getattr(args, "ring_scope", "loops"),
                    readback_bytes=args.readback_bytes, cooperative=bool(cap.launch.get("cooperative")),
                    num_sms=num_sms, timebase=args.timebase,
                    # no --latency leaves it to the default (ktime.direct.direct_latency)
                    latency=args.latency if getattr(args, "latency_named", False) else None)
    if getattr(args, "spill", None) is not None:
        # D19: --spill / --no-spill beat KTIME_SPILL; absent, the process default holds
        planning["spill"] = args.spill
    if getattr(args, "dual_copy", None) not in (None, "auto"):
        planning["dual_copy"] = args.dual_copy      # D18, as the serve does
    if getattr(args, "schedule", None) not in (None, _schedule.DEFAULT) \
            and args.capture_mode != "hang":
        # only a run that names another value than the default carries it, as the serve
        # and the page do, so "--schedule repair" plans (and memo-keys) as no flag does; a hang
        # capture builds as proven whatever it says, so it carries none
        planning["schedule"] = args.schedule
    budget_clock.left()
    cap.stage = "plan" if args.plan_only else "build"
    if cap.args_spec is not None:
        from .ktime import runner as _runner
        for pre in (_runner.buffer_cap_refusal(cap.args_spec, gpu_state=gstate),
                    _runner.kernel_params_cap_refusal(cap.args_spec),
                    _runner.expand_refusal(cap.args_spec, names=cap.arg_names)):
            if pre is not None:
                raise pre
    # a run counts the read-back budget's two shares from the request alone, before any
    # plan (the serve's one count); the build checks them again at its plan
    count = None
    if cap.args_spec is not None and not (args.plan_only or args.build_only):
        from .ktime import check as _kcheck
        floor, count = _kcheck.preplan_refusal(cap.args_spec, planning, gpu_state=gstate)
        if floor is not None:
            raise floor
    if args.plan_only:
        return _ktime_plan_only(cap, args, planning, gstate, verbose)
    built = _ktime_build_and_run(cap, args, planning, gstate, verbose, count)
    if built is None:
        return 0
    build, doc, plan_path, built_warnings = built
    budget_clock.left()
    out_path = _kernel_out(args, ".ktime.json")
    why = _ran_elsewhere(doc.get("run_provenance"), cap.arch, out_path, cap.kept_outputs(plan_path))
    if why is not None:
        raise KtimeError("ktime_arch", why)
    doc["launch"], doc["gpu_type"] = cap.launch, cap.gpu_type
    doc.update(cap.identity())
    # echo the policy the build ran (a lifetime capture forces some), as the serve op does
    req = build.plan_summary.get("request") or {}
    doc.update({k: req[k] for k in _KTIME_POLICY_ECHO if k in req})
    if getattr(args, "capture_fallback", None):
        # the ring it asked for (cmd_ktime), with this capture's own numbers on the hover
        from .ktime import driver as _driver, report_counts
        doc["capture_fallback"] = _driver.fallback_counted(args.capture_fallback,
                                                           report_counts.counts_of(doc))
    # json.dump's bytes, from the C encoder (the 47 MB document of 16k warps: 1.4 s -> 0.5 s)
    cli._write_json_atomic(out_path, lambda f: json_indent.dump(doc, f, 1))
    _ktime_report(args, doc, out_path, built_warnings, verbose)
    return 0


def _ktime_plan_only(cap: _Capture, args, planning: dict, gstate, verbose: bool) -> int:
    """``--plan-only``: the plan a run would build, planned in the room the run's read-back count
    leaves its record (``check.outputs_room``), so the preview names the CTAs the run
    captures. A count that would refuse the run is not a room: the run refuses before planning,
    and the preview still shows a plan, sized against the whole budget."""
    from . import stages
    from .ktime import check as _kcheck, driver as _driver
    from .ktime.model import KtimeError
    count = None
    if cap.args_spec is not None:
        try:
            floor, count = _kcheck.preplan_refusal(cap.args_spec, planning, gpu_state=gstate)
        except KtimeError:          # the GPU-state record's own refusal, which the run raises
            floor = None
        if floor is not None:
            count = None
    with _kcheck.outputs_room(count):
        prepared = _driver.plan_instrumentation(cap.cubin, cap.kernel_sym, **planning)
    preview = prepared.summary()
    preview["launch"] = cap.launch
    if cap.args_spec is not None and args.capture_mode in ("detailed", "lifetime", "direct",
                                                           "counters"):
        from .serve.ktime_refusals import readback_shares_of
        preview["readback"] = readback_shares_of(cap.args_spec, cap.arch, gstate,
                                                 args.readback_bytes, plan=prepared,
                                                 raised=getattr(args, "budget_raised", False))
    stages.attach(preview)
    path = _kernel_out(args, ".ktime-plan.json")
    cli._write_json_atomic(path, lambda f: json.dump(preview, f, indent=1))
    launches = preview.get("work", {}).get("initial_batch_launches", {}).get("total")
    work_note = f"; {launches} initial launches planned" if launches is not None else ""
    print(f"[ktime] plan saved to {path}{work_note}; instrumentation and GPU gates are pending")
    _show_plan_warnings(preview.get("warnings") or [], f"details: {path}")
    _show_timings(preview.get("timings"), verbose)
    return 0


def _ktime_points(args):
    try:
        points_sel = json.loads(args.points) if args.points else None
    except ValueError as e:
        raise _Exit(2, f"--points must be a JSON object {_POINTS_SHAPE}: {e}") from None
    if points_sel is None and (args.sections is not None or args.classes is not None):
        points_sel = {}
    if isinstance(points_sel, dict) and args.sections is not None:
        if "sections" in points_sel:
            raise _Exit(2, "--sections and --points' \"sections\" both name the profiled sections; give one")
        points_sel = {**points_sel, "sections": args.sections}
    if isinstance(points_sel, dict) and args.classes is not None:
        points_sel = {**points_sel, "classes": [c.strip() for c in args.classes.split(",") if c.strip()]}
    return points_sel


def _ktime_checks(cap: _Capture, args, gstate) -> tuple:
    """``(check, its inputs)``: the after-plan check this build runs, the serve's (the budget's
    refusal at the plan, before any shard), and what it reads (``memo.plan_checks``), which the
    build memo keys, since the check can turn a dual copy into the single copy. ``(None, None)``
    for ``--build-only`` and a run without arguments, which run none."""
    if cap.args_spec is None or args.build_only:
        return None, None
    from .ktime import memo as _memo
    from .serve.ktime_refusals import readback_at_plan
    return (readback_at_plan(cap.args_spec, cap.arch, gstate, args.readback_bytes),
            _memo.plan_checks(cap.args_spec, cap.arch, gstate, args.readback_bytes))


def _ktime_memo(args, cap: _Capture, planning: dict, checks: Optional[dict]) -> tuple:
    """``(root, material)`` of the CLI's build memo for this build: the serve's key (cubin, symbol,
    planning, the after-plan check's inputs, tool chain, code) in one directory every CLI run
    shares (``memo.cli_memo_dir``). ``(None, None)`` when the memo is off, and for
    ``--no-degrade``, a build the key does not name."""
    from .ktime import memo as _memo
    root = _memo.cli_memo_dir()
    if root is None or getattr(args, "no_degrade", False):
        return None, None
    material = _memo.key_material(cap.cubin, cap.kernel_sym, planning, checks)
    return (root, material) if material is not None else (None, None)


def _ktime_build_and_run(cap: _Capture, args, planning: dict, gstate, verbose: bool,
                         count: Optional[dict] = None):
    from . import operation_budget as budget_clock, stages
    from .ktime import (check as _kcheck, driver as _driver, memo as _memo, preboot as _preboot,
                        preflight as _kpre, runner as _runner)
    from .serve.ktime_refusals import readback_shares_of
    after_plan, checks = _ktime_checks(cap, args, gstate)
    work, retain_work = tempfile.mkdtemp(prefix="ktime.", dir=args.out), args.keep_work
    try:
        if not args.build_only:
            _preboot.start(cap.gpu_type)   # the GPU's boot runs beside the build
        t0 = time.monotonic()
        # the serve's build memo, kept where every CLI run finds it; --keep-work wants the
        # build's own work files, so it builds (and stores) without looking
        memo_root, material = _ktime_memo(args, cap, planning, checks)
        loaded = (_memo.load(memo_root, material, work)
                  if memo_root is not None and not args.keep_work else None)
        if loaded is not None:
            # as the serve's hit: no plan, so no after-plan check, and none is owed, since the
            # record was built under this same check (its inputs are key) and passed it
            build = loaded.build
            stages.progress("instrumenting", f"{len(build.shards)} shard cubin(s) from the "
                            f"build memo (built {loaded.built_at})")
            stages.note(ktime_memo_hits=1)
            how = f"from the build memo (built {loaded.built_at})"
        else:
            # a build made past a crashed worker or a timed-out tool, or checked with other worker
            # forms than its key names, is not kept (_memo.building)
            with _memo.building(material) as transient, _kpre.after_plan(after_plan), \
                    _kcheck.outputs_room(count):
                build = _driver.build_instrumented(cap.cubin, cap.kernel_sym, workdir=work,
                                                   keep_work=args.keep_work,
                                                   degrade=not getattr(args, "no_degrade", False),
                                                   **planning)
            if memo_root is not None:
                with stages.span("memo_store"):
                    _memo.store(memo_root, material, build,
                                max_bytes=_memo.KEEP_BYTES, transient=transient)
                stages.note(ktime_memo_misses=1)
            how = f"built in {time.monotonic() - t0:.1f}s"
        if args.build_only:
            # a repaired or forced build says so first, since no run summary follows
            from . import ktime_digest as _digest
            from .ktime import schedule as _schedule
            for line in _digest.schedule_lines(_schedule.outcome_of(build.plan_summary),
                                               sys.stdout.isatty()):
                print(line)
        print(f"[ktime] {args.kernel}: {len(build.points)} point(s) in "
              f"{len(build.shards)} shard(s), {how}")
        plan_path = _kernel_out(args, ".ktime-plan.json")
        shares = None
        if cap.args_spec is not None and isinstance(build.plan_summary, dict):
            # the read-back budget's two shares this run reads
            shares = build.plan_summary["readback"] = readback_shares_of(
                cap.args_spec, cap.arch, gstate, args.readback_bytes, build=build,
                raised=args.budget_raised)
            _kcheck.outputs_for_sizing(build, count)
        summary = {**build.plan_summary, "launch": cap.launch}
        cli._write_json_atomic(plan_path, lambda f: json.dump(summary, f, indent=1))
        print(f"[ktime] build summary -> {plan_path}")
        built_warnings = list(dict.fromkeys(build.warnings))
        _show_plan_warnings(built_warnings, f"details: {plan_path}")
        budget_clock.left()
        if args.build_only:
            retain_work = True
            print(f"[ktime] build only; instrumented cubins under {work}")
            stages.phase_end()
            _show_timings(stages.collect(), verbose)
            return None
        cap.stage = "run"
        _preboot.release()                 # the capture's own batch keeps the container now
        doc = _runner.run_build(build, cap.cubin, cap.launch, cap.args_spec, gpu_type=cap.gpu_type,
                                eval_timeout_s=args.timeout, texts=build.facts.texts,
                                pcs=[build.facts.origin(i) for i in range(len(build.facts.texts))],
                                # past the default budget the dispatch runs under the ceiling
                                readback_bytes=_kcheck.run_budget(build, shares,
                                                                  args.readback_bytes),
                                l2_start=args.l2_start, gpu_state=gstate)
    finally:
        _preboot.finish()
        if not retain_work:
            shutil.rmtree(work, ignore_errors=True)
    return build, doc, plan_path, built_warnings


def _ktime_report(args, doc: dict, out_path: str, built_warnings: list, verbose: bool) -> None:
    from . import ktime_digest as _digest, stages
    from .ktime import gpu_state as _gpu_state
    from .ktime_lens import lens_summary, schedule_label, wait_source_text
    lens = lens_summary(doc)
    if getattr(args, "summary_file", None):
        view = {**_digest.summary_view(doc, lens), "path": out_path}
        cli._write_json_atomic(args.summary_file, lambda f: f.write(_digest.dumps(view)))
    # the label first, on its own line, with the rows it changed or the pairs it forced
    for line in _digest.schedule_lines(doc.get("schedule"), sys.stdout.isatty()):
        print(line)
    print(f"[ktime] {lens['headline']}")
    km = lens["key_metrics"]
    print(f"   points fired {km['points_fired']}/{km['points_planned']} on {km['warps']} warp(s); "
          f"{km['shards']} shard(s); {km['points_free']} free / {km['points_paid']} paid capture(s); L2 "
          f"start {doc.get('l2_start', 'none')}")
    if state_words := _gpu_state.summary_words(doc.get("gpu_state")):
        print(f"   GPU state before each measured launch: {state_words}")
    for ev in lens["evidence"]:
        scope = ev.get("wait_scope")
        suffix = (f" ({scope.replace('_', ' ')})" if scope else
                  f" ({100 * ev['share']:.1f}%)" if ev["share"] is not None else "")
        print(f"   wait point {ev['point']}: median {ev['median_cycles']} cy"
              f"{suffix} <- {wait_source_text(ev)}")
    # the label, a caveat too, was the first line
    caveats = [c for c in dict.fromkeys(lens["caveats"])
               if c not in built_warnings and c != schedule_label(doc)]
    _show_notes("note", caveats, caveats[:3], f"capture data: {out_path}")
    print(f"[ktime] wrote {out_path}")
    stages.phase_end()
    _show_timings(stages.collect(), verbose)


class _SassTraceRun(NamedTuple):
    outcome: object
    l2_rec: dict
    warm_kernel: object


def _async_refusal_lines(summary: dict, limit: int = 8) -> list:
    refused = ((summary or {}).get("async_dests") or {}).get("refused") or []
    lines = [f"   async row {r.get('row')} not captured: {r.get('why')}"
             for r in refused[:limit] if isinstance(r, dict)]
    if len(refused) > limit:
        lines.append(f"   ... {len(refused) - limit} more asynchronous row(s) "
                     f"refused: async_dests.refused in the plan JSON")
    return lines


def cmd_sass_trace(args) -> int:
    from . import operation_budget as budget_clock
    from .ktime.model import KtimeError
    from .ktime.plan import KtimeUnavailable
    from .sasstrace.model import SasstraceError
    from .serve.sasstrace_ops import l2_start_refusal
    _remove_stale(args.error_file)
    try:
        deadline = budget_clock.after(args.total_timeout)
    except ValueError as e:
        print(f"invalid sass-trace budget: {e}")
        return 2
    _l2, l2_why = l2_start_refusal(args.l2_start, args.capture_mode)
    if l2_why is not None:
        print(f"invalid sass-trace request: {l2_why}")
        return 2
    cap = _Capture(args, "sass_trace")
    try:
        with budget_clock.scope(deadline):
            warps, planning = _sass_trace_setup(cap, args)
            os.makedirs(args.out, exist_ok=True)
            if args.plan_only:
                from .sasstrace import driver as _driver
                prepared = _driver.plan_instrumentation(cap.traced, cap.kernel_sym, **planning)
                preview = prepared.summary()
                preview["launch"], preview["warps"] = cap.launch, warps
                from . import abi as _abi
                with _abi.readback_budget(args.readback_bytes):
                    preview["cost"] = prepared.cost(warps["count"], _kr_budget())
                if getattr(cap, "sass_blocks", None):
                    preview["sass_blocks"] = cap.sass_blocks
                path = _kernel_out(args, ".sasstrace-plan.json")
                cli._write_json_atomic(path, lambda f: json.dump(preview, f, indent=1))
                print(f"[sass-trace] plan saved to {path}: {preview['slots']['total']} slot(s); "
                      f"instrumentation and GPU gates are pending")
                print(f"[sass-trace] {_cost_words(preview['cost'], preview['ring'])}")
                for line in _async_refusal_lines(preview):
                    print(line)
                return 0
            work, retain_work = tempfile.mkdtemp(prefix="sasstrace.", dir=args.out), args.keep_work
            try:
                build = _sass_trace_build(cap, args, warps, planning, work, deadline)
                for line in _async_refusal_lines(build.plan_summary):
                    print(line)
                budget_clock.left()
                if args.build_only:
                    retain_work = True
                    print(f"[sass-trace] build only; the instrumented cubin is {build.cubin_path}")
                    return 0
                run = _sass_trace_run(cap, args, warps, build, deadline)
            finally:
                if not retain_work:
                    shutil.rmtree(work, ignore_errors=True)
            budget_clock.left()
            _sass_trace_write(cap, args, warps["first"], build, run)
            return 0
    except _Exit as e:
        return e.emit()
    except (SasstraceError, KtimeError, budget_clock.ToolFailure) as e:
        return _refused(args, "sass-trace", cap.stage, e)
    except KtimeUnavailable as e:
        return _refused(args, "sass-trace", cap.stage, e, unavailable=True)


def _sass_trace_setup(cap: _Capture, args):
    from .sasstrace import runner as _runner
    from .sasstrace.model import (SasstraceError, validate_fence, validate_keep, validate_profile,
                                  validate_reads)
    if getattr(args, "address_map", False):
        # §3e, as the sass_trace op refuses them: a map runs every warp and records no row, so what picks warps,
        # rows or a ring has nothing to pick (a --range once left rows unprobed, unnamed)
        clash = [flag for flag, given in (
            ("--warps", args.warps), ("--cta", args.cta), ("--range", args.range),
            ("--sass-blocks", getattr(args, "sass_blocks", None)), ("--ring-bytes", args.ring_bytes),
            ("--keep", getattr(args, "keep", None)), ("--reads", getattr(args, "reads", None)),
            ("--profile", None if args.profile == "auto" else args.profile),
            ("--capture-mode crash", True if args.capture_mode == "crash" else None)) if given is not None]
        if clash:
            raise _Exit(2, "invalid sass-trace request: an address map runs every warp and records no row, so "
                           f"it takes no {', '.join(clash)}")
    cap.request()
    cap.target("invalid sass-trace request: ",
               lambda words: SasstraceError("sasstrace_arch", words), args.timeout is not None)
    address_log = getattr(args, "address_log", False)
    if address_log and (getattr(args, "address_map", False) or getattr(args, "reads", None)):
        raise _Exit(2, "invalid sass-trace request: --address-log records only address registers, so it "
                       "takes no --reads and no --address-map")
    # §3f: an address log naming no warps records every warp of as many whole blocks as the budget holds
    whole_blocks = address_log and args.warps is None and args.cta is None
    try:
        cap.grid, cap.block, cap.launch = _launch_of(args, args.kernel, cap.plan, cap.gpu_type)
        if not whole_blocks:
            first_warp, n_warps = _sass_trace_warps(args, cap.grid, cap.block)
        fence = validate_fence(args.fence)
        reads = validate_reads(getattr(args, "reads", None))
        keep = validate_keep(getattr(args, "keep", None), args.capture_mode)
        if args.readback_bytes is None:
            # docs/SASS_TRACE.md §2: the ring, its budget check and the run all read this budget
            args.readback_bytes = _runner.default_readback_bytes()
        if args.timeout is None:
            args.timeout = 10.0 if args.capture_mode == "crash" else 120.0
        if whole_blocks:
            from .serve.sasstrace_ops import log_warps
            first_warp = 0
            n_warps, ring_bytes, ring_cut = log_warps(cap.grid, cap.block, args.readback_bytes,
                                                      args.ring_bytes)
        else:
            ring_bytes, n_warps, ring_cut = _runner.fit_capture(args.ring_bytes, n_warps,
                                                                args.readback_bytes)
        if ring_cut:
            print(f"[sass-trace] {ring_cut}")
        profile = validate_profile(args.profile)
        rows_range = None
        if args.range:
            lo, hi = (int(x) for x in args.range.split(","))
            if not 0 <= lo < hi:
                raise ValueError("--range is LO,HI with 0 <= LO < HI")
            rows_range = (lo, hi)
    except (ValueError, SasstraceError) as e:
        cap.drop_plan()
        raise _Exit(2, f"invalid sass-trace request: {e}") from None
    cap.bind_args()
    total_warps = _runner.warps_of_launch(cap.launch)
    if first_warp + n_warps > total_warps:
        raise _Exit(2, f"invalid --warps: {first_warp}..{first_warp + n_warps - 1} "
                       f"is outside the launch's {total_warps} warp(s)")
    cap.load_cubin()
    from . import cubin_cluster
    from .sasstrace import driver as _driver, slots as _sslots
    try:
        first_warp, n_warps, wg_note = _sslots.warpgroup_selection(
            _driver.function_texts(cap.cubin, cap.kernel_sym) or [], cap.block, first_warp, n_warps,
            given=args.cta is not None or args.warps is not None, spell=lambda f, c: f"--warps {f},{c}")
        if wg_note:
            ring_bytes, n_warps, again = _runner.fit_capture(args.ring_bytes, n_warps,
                                                             args.readback_bytes)
            print(f"[sass-trace] {wg_note}")
            if again:
                print(f"[sass-trace] {again}")
        # The plan's cluster rides the bytes the trace is built from and launches, and the launch names it,
        # as in the serve's trace (serve/sasstrace_ops.py): a cubin that declares none gets it, and one
        # compiled for another refuses. cap.cubin stays the file's bytes, which the document's
        # cubin_sha256 and a --sass-blocks report name.
        cap.traced = cap.cubin
        cluster = cap.plan.wire.get("cluster") if cap.plan is not None else None
        if cluster is not None:
            cap.traced, injected = cubin_cluster.for_dispatch(cap.cubin, cap.kernel_sym, cluster, cap.grid)
            cap.launch["cluster"] = cubin_cluster.check_cluster(cluster)
            cap.cluster_injected = injected and injected["cluster"]
    except (SasstraceError, cubin_cluster.ClusterError) as e:
        raise _Exit(2, f"invalid sass-trace request: {e}") from None
    # A cooperative grid must be resident at once, and a cluster kernel takes no cooperative launch:
    # the planner checks both, as it does for the serve.
    residency = ({"cooperative": True, "num_sms": _ktime_num_sms(cap, None)}
                 if cap.launch.get("cooperative") else {})
    spans = _sass_trace_blocks(cap, args) if getattr(args, "sass_blocks", None) else None
    if getattr(args, "address_map", False):
        # §3e: every warp runs; the map's room is the whole read-back budget in effect
        from .sasstrace import addrmap as _addrmap
        spec = _addrmap.spec_of(cap.cubin, cap.kernel_sym, cap.args_spec, cap.launch, args.readback_bytes)
        return {"first": 0, "count": total_warps}, dict(
            arch=cap.arch, grid=cap.grid, block=cap.block, ring_bytes=None, profile="vector",
            rows_range=None, crash=False, keep=keep, addrmap=spec, **residency)
    return {"first": first_warp, "count": n_warps}, dict(
        arch=cap.arch, grid=cap.grid, block=cap.block, ring_bytes=ring_bytes, profile=profile,
        rows_range=rows_range, fence=fence, crash=args.capture_mode == "crash", reads=reads, keep=keep,
        **({"address_log": True} if address_log else {}), **residency,
        # §2: no --ring-bytes sizes the ring from the program, up to the largest that fits, and a loop-free
        # program's up to the largest whose buffer still comes back inline
        **({"row_spans": spans} if spans else {}), ring_auto=args.ring_bytes is None,
        ring_inline=_runner.inline_ring(n_warps) if args.ring_bytes is None else None)


def _kr_budget() -> int:
    from .ktime import runner as _kr
    return _kr.readback_budget_bytes()


def _cost_words(c: dict, ring_of: dict) -> str:
    """One line of a plan's cost (docs/SASS_TRACE.md §7), with the plan ``ring``'s why."""
    mib = 1 << 20
    ring = (f"{c['ring_bytes'] / mib:g} MiB" if c["ring_bytes"] >= mib else f"{c['ring_bytes'] >> 10} KiB")
    return (f"cost: {c['bytes_per_record']} B a record, {c['records_kept_per_warp']} kept per warp "
            f"(keep {c['keep']}, a {ring} ring, {ring_of['why']}), buffer {c['buffer_bytes'] / mib:.2f} "
            f"MiB of a {c['readback_bytes'] / mib:g} MiB read-back; the copy runs {c['rows']['copy']} rows "
            f"for the original's {c['rows']['copied']}, {c['static_slowdown']}x counted statically "
            f"({c['records_per_pass']} records each time every recorded row runs once)")


def _sass_trace_blocks(cap: _Capture, args):
    """``--sass-blocks REPORT.json[:IDS]`` (docs/SASS_TRACE.md §3c) -> the row spans of the asked
    ``__sass__`` blocks, from the inline-sass report of the traced cubin; the blocks go on ``cap``."""
    import re
    from . import nvtools
    from .serve import sasstrace_blocks as _sblocks
    path, sep, ids = args.sass_blocks.rpartition(":")
    if not sep or not re.fullmatch(r"\d+(,\d+)*", ids):
        path, ids = args.sass_blocks, ""
    ask, why = _sblocks.validate([int(k) for k in ids.split(",")] if ids else True)
    if why is not None:
        raise _Exit(2, f"invalid sass-trace request: --sass-blocks REPORT.json[:IDS]: {why}")
    try:
        with open(path, "rb") as f:
            report = json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError) as e:
        raise _Exit(2, f"invalid sass-trace request: --sass-blocks: cannot read the inline-sass "
                       f"report {path} ({type(e).__name__})") from None
    spans, blocks, why = _sblocks.report_spans(report, cap.cubin,
                                               nvtools.disasm(cap.cubin_path, only=cap.kernel_sym),
                                               cap.kernel_sym, ask)
    if why is not None:
        raise _Exit(2, f"invalid sass-trace request: {why}")
    cap.sass_blocks = blocks
    for b in blocks:
        print(f"[sass-trace] {b['label']} (lines {b['lines'][0]}-{b['lines'][1]}): "
              + (", ".join(f"rows [{lo}, {hi})" for lo, hi in b["rows"]) if "rows" in b
                 else f"not traced: {b['why']}"))
    return spans


def _sass_trace_warps(args, grid, block):
    from .sasstrace.model import validate_warps
    from .serve.sasstrace_ops import default_warps, parse_warps, warps_of_cta
    if args.cta is not None:
        cta = [int(x) for x in str(args.cta).split(",")]
        sel, why = parse_warps({"cta": cta, "warp": "all" if args.warp == "all" else int(args.warp)})
        got, why = (None, why) if why else warps_of_cta(sel, grid, block)
        if why:
            raise ValueError(why)
        return validate_warps(*got)
    if args.warps is None:
        # docs/SASS_TRACE.md §9: no --warps and no --cta traces every warp of block 0, up to 8
        (first, count), note = default_warps(block, all_words="--cta 0 --warp all")
        if note:
            print(f"[sass-trace] {note}")
        return validate_warps(first, count)
    parts = [int(x) for x in str(args.warps).split(",")]
    if not 1 <= len(parts) <= 2:
        raise ValueError("--warps is FIRST or FIRST,COUNT")
    return validate_warps(parts[0], parts[1] if len(parts) > 1 else 1)


def _sass_trace_build(cap: _Capture, args, warps: dict, planning: dict, work: str, deadline):
    from .sasstrace import driver as _driver
    cap.stage = "build"
    t0 = time.monotonic()
    build = _driver.build_instrumented(cap.traced, cap.kernel_sym, workdir=work, keep_work=args.keep_work,
                                       deadline=deadline, **planning)
    print(f"[sass-trace] {args.kernel}: {len(build.slots)} slot(s) over {len({s.row for s in build.slots})} "
          f"row(s), {build.identity['inserted']} row(s) inserted, profile {build.profile}, registers "
          f"{build.identity['regcount']['base']} -> {build.identity['regcount']['declared']}, built in "
          f"{time.monotonic() - t0:.1f}s")
    cli._write_json_atomic(_kernel_out(args, ".sasstrace-plan.json"), lambda f: json.dump(
        {**build.plan_summary, "launch": cap.launch, "warps": warps}, f, indent=1))
    shown = list(dict.fromkeys(build.warnings))
    lead = [w for w in shown[:1] if w.startswith("auto:")]
    for w in lead + [w for w in shown[-3:] if w not in lead]:
        print(f"   warning: {w}")
    return build


def _sass_trace_run(cap: _Capture, args, warps: dict, build, deadline) -> _SassTraceRun:
    from . import mcp_exec
    from .sasstrace import runner as _runner
    cap.stage = "run"
    l2_state, l2_wire, l2_note = mcp_exec.l2_start_request(args.l2_start, what="the SASS trace")
    warm_kernel = (mcp_exec.WarmKernel(bytes(cap.traced), build.function, dict(cap.launch),
                                       mcp_exec.kernel_param_count(cap.args_spec)) if l2_state == "warm"
                   else None)
    common = dict(first_warp=warps["first"], n_warps=warps["count"], gpu_type=cap.gpu_type,
                  eval_timeout_s=args.timeout, deadline=deadline, readback_bytes=args.readback_bytes)
    with mcp_exec.l2_start_scope(l2_wire, warm_kernel=warm_kernel):
        if args.capture_mode == "crash":
            outcome = _runner.run_crash(build, cap.launch, cap.args_spec, **common)
        else:
            outcome = _runner.run_build(build, cap.traced, cap.launch, cap.args_spec, **common)
    if l2_note:
        outcome.warnings.append(l2_note)
    l2_rec = mcp_exec.l2_start_record(l2_wire, echoed=outcome.stopped is None)
    return _SassTraceRun(outcome, l2_rec, warm_kernel)


def _sass_trace_write(cap: _Capture, args, first_warp: int, build, run: _SassTraceRun) -> None:
    from . import mcp_exec
    from .sasstrace.model import LANES, SasstraceError
    from .serve.sasstrace_ops import build_document
    out_path = _kernel_out(args, ".sasstrace.json")
    why = _ran_elsewhere(run.outcome.provenance, cap.arch, out_path,
                         cap.kept_outputs(_kernel_out(args, ".sasstrace-plan.json")))
    if why is not None:
        raise SasstraceError("sasstrace_arch", why)
    subject = {"name": os.path.basename(cap.cubin_path), "function": args.kernel,
               "symbol": cap.kernel_sym, "launch": cap.launch, "patch_id": 0,
               "stack_version": "original", "capture_mode": args.capture_mode,
               **({"sass_blocks": cap.sass_blocks} if getattr(cap, "sass_blocks", None) else {})}
    doc = build_document(build, run.outcome, subject, arch=cap.arch, gpu_type=cap.gpu_type,
                    num_lanes=LANES, l2_start=run.l2_rec["l2_start"])
    doc.update(run.l2_rec)
    doc.update(cap.identity())
    if cap.cluster_injected:
        # as the serve's document says it (serve/run/records.py measured_build): the file's hash, and
        # beside it the hash of the bytes that carried the plan's cluster to the GPU
        doc["dispatched_cubin_sha256"] = hashlib.sha256(cap.traced).hexdigest()
        doc["cluster_injected"] = cap.cluster_injected
    if run.warm_kernel is not None:
        doc["l2_warm"] = mcp_exec.l2_warm_record(run.warm_kernel)
    from .sasstrace import decode as _decode
    bin_path = _kernel_out(args, ".sasstrace.bin")
    stored, doc["records_encoding"] = _decode.stored_records(run.outcome.raw)
    with open(bin_path, "wb") as f:
        f.write(stored)
    doc["records_file"] = os.path.basename(bin_path)
    cli._write_json_atomic(out_path, lambda f: json.dump(doc, f, indent=1))
    _print_sass_trace(doc, run.outcome, first_warp, out_path, bin_path)


def _print_sass_trace(doc: dict, outcome, first_warp: int, out_path: str, bin_path: str) -> None:
    from .sasstrace import page as _page
    print(f"[sass-trace] {doc['summary']['headline']}")
    am = doc.get("addrmap")
    if am:
        # §3e: each buffer's ranges, first ones shown; the document holds them all up to its cap
        for b in am["buffers"] + [{"name": "shared", **am["shared"]}]:
            for side in ("read", "write"):
                s = b[side]
                shown = ", ".join(f"[{lo}, {hi})" for lo, hi in s["ranges"][:4])
                print(f"   {b['name']} {side}: {s['bytes']:,} byte(s) in {s['ranges_total']:,} range(s)"
                      + (f": {shown}{', ...' if s['ranges_total'] > 4 else ''}" if shown else ""))
        lst = am["list"]
        if lst["count"]:
            print(f"   {lst['count']:,} access(es) in no buffer; the first {lst['kept']:,} are listed")
        tma = am.get("tma") or {}
        if tma.get("count"):
            print(f"   {tma['count']:,} TMA copies: {tma['expanded']:,} expanded"
                  + (f", {tma['count'] - tma['kept']:,} past the cap of {tma['cap']:,}"
                     if tma["count"] > tma["kept"] else ""))
        for r, e in list((tma.get("not_expanded") or {}).items())[:3]:
            print(f"   row {r}: {e['copies']:,} TMA copies not expanded: {e['why']}")
        for r, why in list(am["rows"].get("unmapped", {}).items())[:3]:
            print(f"   row {r} not mapped: {why}")
        from .sasstrace import addrmap as _addrmap
        csv_path = os.path.splitext(out_path)[0] + ".addrmap.csv"
        with open(csv_path, "w") as f:
            f.write(_addrmap.to_csv(am))
        print(f"[sass-trace] wrote {out_path} and {csv_path}")
        return
    states = {w["warp"]: w for w in (doc.get("stopped") or {}).get("warps") or []}
    for t in doc["traces"]:
        lost = f", {t['lost']} lost" if t["lost"] else ""
        seen = "" if t["seen"] else " (never took the traced path)"
        st = states.get(t["warp"])
        where = f"; {st['state']}" if st else ""
        if st and st.get("last"):
            where += f", last wrote at {st['last']['pc']:#x} {st['last']['sass']}"
        print(f"   warp {t['warp']}: {t['records']} record(s){lost}{seen}{where}")
    for w in (doc.get("warnings") or [])[-3:]:
        print(f"   note: {w}")
    first = next((w.warp for w in outcome.decoded.warps if w.seen), first_warp)
    preview = _page.page_of(outcome.decoded, first, list(range(4)), 0, 8, doc=doc)
    print(_page.encode(preview, "table", doc), end="")
    if (doc.get("reads") or {}).get("mode") == "address":
        # §3f: every recorded execution's addresses, one line a lane
        log = _page.addresses_csv(outcome.decoded, doc)
        csv_path = os.path.splitext(out_path)[0] + ".addresses.csv"
        with open(csv_path, "w") as f:
            f.write(log["csv"])
        print(f"[sass-trace] {log['lines']:,} address line(s)"
              + (f", {log['past_cap']:,} more past the cap" if log["past_cap"] else "") + f": {csv_path}")
    print(f"[sass-trace] wrote {out_path} and {bin_path}; every record: `lineinfo-split sass-trace-get "
          f"{out_path} --warp {first} --lanes 0-7 --format rows|csv|table`")
