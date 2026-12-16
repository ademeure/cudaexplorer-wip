"""A TOML launch plan file for the capture verbs, resolved with no serve.

``lineinfo-split ktime | sass-trace | trace | explain --plan-file k.toml`` and
``kernelbox.ktime(plan=...)`` take the serve's declarative plan instead of
a hand-written args_spec, resolved in the serve's order through the launch package the serve's
run ops use too (``lineinfo_split/launch/``): the kernel's parameters
(``launch.entry.resolve_entry_args``; names come from the source, so a bare ``.cubin`` needs
``--source``), ``plan_eval.evaluate`` / ``resolve_state`` (TOML only: a python plan runs user
code behind the serve's trust gate), ``launch.wire.wire_from_resolved``, then the verb's
args_spec resolvers (ktime / sass-trace). The CUDA trace's keywords come from the serve's trace
inputs (``serve/run/trace.py:plan_trace_kwargs``). This module imports nothing from the serve.

Caller flags outrank the plan, which outranks verb defaults. ``sm_side`` fills are refused (the
serve measures them per GPU); ``page_side`` / ``side_hash`` pass (the worker measures them and
every capture verifies). h5 bindings resolve relative to the plan file's directory.

A kernel's in-file ``#plan`` block in the source (docs/PLAN_DEFINES.md §3) is its plan's lowest layer,
read from the source text by the serve's own scanner (:func:`infile_layer`): with no ``--plan-file``
it is the plan, and a ``--plan-file`` merges on top of it. With no plan file, h5 bindings resolve
relative to the source's directory, the only directory such a plan has here.
"""
from __future__ import annotations

import contextvars
import hashlib
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Optional

from .launch.refusal import refusal_text as _refusal_text


class PlanFileError(ValueError):
    """The plan file cannot give this verb a launch; the words say why."""


def _require_toml(path: str) -> None:
    if not str(path).endswith(".toml"):
        raise PlanFileError(
            f"--plan-file takes a TOML plan, not "
            f"{os.path.basename(path)!r}: a python plan runs user code, which "
            "only a serve evaluates (behind its trust gate). `lineinfo-split "
            "plan-new <src.cu> --kernel K` writes a TOML default to start from")
    if not os.path.isfile(path):
        raise PlanFileError(f"--plan-file {path}: no such file")


def infile_layer(source: Optional[str], kernel: Optional[str]) -> Optional[dict]:
    """The in-file ``#plan`` layer of ``kernel`` (its source name, a qualified name like ``ns::k``, or
    its mangled symbol) in the ``source`` text, as the serve keeps it, or None. With no ``kernel``, the
    source's only kernel's. PlanFileError for a block the scanner refuses."""
    from . import plan_infile
    if not source or not os.path.isfile(source):
        return None
    try:
        with open(source, encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return None
    if plan_infile.PLAN_MARK not in text:
        return None
    try:
        scan = plan_infile.scan_file(text)
    except plan_infile.InfilePlanError as e:
        raise PlanFileError(f"{source}: {e} ({e.code})") from None
    if kernel is None:
        kernel = next(iter(scan.kernels)) if len(scan.kernels) == 1 else None
    elif kernel not in scan.kernels:
        spelled = kernel
        if kernel.startswith("_Z"):
            from .entries import demangle
            spelled = demangle([kernel]).get(kernel, kernel)
        kernel = plan_infile.kernel_base_name(spelled)
    block = scan.kernels.get(kernel, (0, None))[1] if kernel else None
    return plan_infile.block_layer(source, block) if block is not None else None


def verb_infile_layer(options: dict, kernel: Optional[str] = None) -> Optional[dict]:
    """The in-file layer a capture verb runs under, from its parsed ``options`` (``vars(args)``):
    the ``--kernel``'s (else ``kernel``'s) block in ``--source``, else in a ``.cu`` target. None when
    ``--args`` names the arguments, which outrank any plan."""
    if options.get("args") is not None:
        return None
    target = options.get("target")
    source = options.get("source") or (target if isinstance(target, str) and target.endswith(".cu") else None)
    return infile_layer(source, options.get("kernel") or kernel)


def plan_label(path: Optional[str], infile: Optional[dict]) -> str:
    """The plan named to a person: the plan file, its in-file layer, or both."""
    from .plan_eval import infile_where
    if infile is None:
        return str(path)
    return f"{path} over {infile_where(infile)}" if path else infile_where(infile)


def _state(path: Optional[str], infile: Optional[dict] = None) -> dict:
    """The plan's state: the plan file's TOML over the in-file layer's, before its sweep expands."""
    from . import plan_eval
    if path is not None:
        _require_toml(path)
    inherited: dict = {}
    try:
        explicit = {}
        if path is not None:
            with open(path, encoding="utf-8") as f:
                explicit = plan_eval.load_toml_state(f.read())
        if infile is not None:
            state, stack = plan_eval.stacked_plan(infile, explicit)
            inherited = stack.inherited
        else:
            state = plan_eval.merge_plan_states({}, explicit)
        return plan_eval.expand_sweep(state)[0]
    except plan_eval.PlanError as e:
        # a sweep over an inherited C++ define names the block it came from, as the evaluation's refusal does;
        # the sweep's other refusals are about the kernel's own [sweep] and keep their own words
        from .plan_task import SWEEP_CPP_DEFINE
        if getattr(e, "code", None) == SWEEP_CPP_DEFINE:
            plan_eval._say_inherited(e, infile, inherited)
        raise PlanFileError(f"{plan_label(path, infile)}: {e.stage}: {e}") from None


def note_explicit(path: Optional[str]) -> dict:
    """The plan file's state for the in-file note (plan_eval.stack_note), {} with none; one that does not read
    or parse is {} here too, since the verb refuses it in its own words."""
    from . import plan_eval
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return plan_eval.load_toml_state(f.read())
    except (OSError, UnicodeError, plan_eval.PlanError):
        return {}


def _shape_state(path: Optional[str], shape: Optional[str] = None, infile: Optional[dict] = None) -> dict:
    """The plan state with ``shape`` (else the default) merged as ``plan_eval.select_shape`` does."""
    from . import plan_eval
    state = _state(path, infile)
    try:
        return plan_eval.select_shape(state, shape)[0]
    except plan_eval.PlanError as e:
        raise PlanFileError(f"{plan_label(path, infile)}: {e.stage}: {e}") from None


def plan_gpu(path: Optional[str], infile: Optional[dict] = None) -> Optional[str]:
    """The plan's ``gpu`` key before evaluation: the compile arch follows the run's GPU."""
    state = _state(path, infile)
    gpu = state.get("gpu", state.get("gpu_type"))
    return gpu if isinstance(gpu, str) and gpu.strip() else None


def launch_geometry(path: Optional[str], shape: Optional[str] = None, infile: Optional[dict] = None) -> dict:
    """The plan's launch from its TOML before anything compiles: ``{"grid", "block"[,
    "shmem"][, "cooperative"][, "exec"]}`` as wire_from_resolved carries them (dims resolved, a symbolic
    grid X left symbolic, unset None), checked by the plan contract's own readers so the words
    are the evaluation's. PlanFileError when the launch cannot happen."""
    from . import plan_eval
    from .abi import DimError, eval_dim, resolve_dims
    state = _shape_state(path, shape, infile)
    try:
        dims = state.get("dims")
        if dims is not None and not isinstance(dims, dict):
            raise plan_eval.PlanError("contract", "'dims' must be a dict "
                                      "{name: int|expr}")
        try:
            dims_res = resolve_dims(dims) if dims else {}
        except DimError as e:
            raise plan_eval.PlanError("contract", f"'dims': {e}") from None
        grid = plan_eval._dims3(state.get("grid"), "'grid'", allow_symbol=True)
        block = plan_eval._dims3(state.get("block"), "'block'")
        plan_eval._check_launch_caps(grid, block, dims_res)
        out = {}
        for key, v in (("grid", grid), ("block", block)):
            out[key] = (plan_eval._geom_expr_ints(v, dims_res, key)
                        if isinstance(v, str) else v)
        smem = state.get("smem", state.get("shmem"))
        if smem is not None:
            plan_eval._check_smem_cap(smem, dims_res)
            out["shmem"] = (int(eval_dim(smem, dims_res))
                            if isinstance(smem, str) else smem)
        from .plan_eval import resolve_gpu_count
        try:
            gpu_count = resolve_gpu_count(state, implied=any(
                isinstance(a, dict) and (a.get("gpu_id") or a.get("num_gpu"))
                for a in (state.get("args") or {}).values()))
        except ValueError as e:
            raise plan_eval.PlanError("contract", str(e)) from None
        if "multi_gpu" in state:
            out["multi_gpu"] = state["multi_gpu"]
        if gpu_count != 1 or "gpu_count" in state:
            out["gpu_count"] = gpu_count
        cooperative = state.get("cooperative", False)
        if not isinstance(cooperative, bool):
            raise plan_eval.PlanError("contract", "'cooperative' must be true "
                                      "or false")
        if cooperative:
            out["cooperative"] = True
        from .plan_launch import exec_table
        side = exec_table(state.get("exec"))
        if side is not None:
            out["exec"] = side
    except plan_eval.PlanError as e:
        raise PlanFileError(f"{plan_label(path, infile)}: {e.stage}: {e}") from None
    return out


def source_for(target: str, source: Optional[str]) -> str:
    """The ``.cu`` whose parameter names a plan binds: the target, or ``--source`` for a ``.cubin``."""
    if source:
        if not os.path.isfile(source):
            raise PlanFileError(f"--source {source}: no such file")
        return source
    if str(target).endswith(".cubin"):
        raise PlanFileError(
            "a plan names the kernel's parameters, and a .cubin does not "
            "carry their names: pass the kernel's source with --source "
            "k.cu (the .cu the cubin was built from), or pass the .cu "
            "itself, or give --args instead of --plan-file")
    return target


def _cfg(workdir: str, plan_dir: str, name: str, source: str, arch: str):
    from .launch.context import PlanContext
    # a local human running their own CLI: the serve's trusted host path
    return PlanContext(workdir=workdir, data_dir=plan_dir, arch=arch,
                       gpu_type=None, sources={name: os.path.abspath(source)},
                       cubins={}, actor="human:local")


def _name_of(source: str) -> str:
    stem = os.path.splitext(os.path.basename(source))[0]
    return re.sub(r"[^A-Za-z0-9_.-]", "_", stem) or "plan"


def _sm_side_refusal(where: str) -> PlanFileError:
    return PlanFileError(
        f"{where}: an 'sm_side' or 'sm_supplemental' fill is measured per GPU by the serve "
        "(a map of the chip the run lands on); the CLI has no "
        "such step. Run this plan through a serve, or give the buffer "
        "another fill")


@dataclass
class PlanLaunch:
    """A plan evaluated for one kernel: ``resolved`` (plan@1's resolved form) and ``wire`` (the
    request-shaped layer the serve's resolvers read)."""
    path: str
    kernel: str
    source: str
    name: str
    cfg: object
    resolved: dict
    wire: dict
    cubin_path: Optional[str] = None
    notes: list = field(default_factory=list)
    # the source parses the evaluation made, which args_spec reads instead of parsing again: a
    # cache, so neither compared nor printed
    parses: dict = field(default_factory=dict, compare=False, repr=False)


#: (source sha, path, kernel, includes) -> parsed parameter rows, live only inside one
#: :func:`plan_args` call; a context variable, so threads never share it
_PARAMS_MEMO = contextvars.ContextVar("plan_file_params_memo", default=None)


def _signature_meta(cfg, name: str, cubin_path: Optional[str], kernel: str,
                    source: str, includes, verb: str, parses: dict):
    """Parameter rows for the evaluation: ``resolve_entry_args`` with a cubin (ktime /
    sass-trace), its source parse kept in ``parses``, else the source parse the CUDA trace
    binds by."""
    from . import abi
    if cubin_path is not None:
        from .launch.entry import resolve_entry_args
        _e, _sym, _spec, meta, _dims, err = resolve_entry_args(
            cfg, name, cubin_path, kernel, 32, None, stage=verb, parses=parses)
        if err is not None:
            raise PlanFileError(f"kernel {kernel!r}: {_refusal_text(err)}")
        return meta
    from . import trace as trace_mod
    inc = list(includes or []) or [os.path.dirname(os.path.abspath(source))]
    # one libclang parse per source, kernel and include path per plan_args call (a 7-shape,
    # 3-variant task once took 28 parses of ~0.8 s)
    memo, key = _PARAMS_MEMO.get(), None
    if memo is not None:
        try:
            with open(source, "rb") as fh:
                key = (hashlib.sha256(fh.read()).hexdigest(), os.path.abspath(source),
                       kernel, tuple(inc))
        except OSError:
            key = None
    raw = memo.get(key) if key is not None else None
    if raw is None:
        raw = trace_mod._kernel_params(source, kernel, inc)
        if raw is not None and key is not None:
            memo[key] = tuple(raw)
    if raw is None:
        raise PlanFileError(f"kernel {kernel!r}: its parameters could not be "
                            f"parsed from {source}")
    spec, meta, why = abi.derive_args([t for t, _n in raw],
                                      [n for _t, n in raw], nthreads=32,
                                      dims={})
    if why is not None:
        raise PlanFileError(f"kernel {kernel!r}: {why}")
    return meta


def evaluate(path: Optional[str], *, kernel: str, source: str, workdir: str,
             arch: str, cubin_path: Optional[str] = None, includes=(),
             verb: str = "ktime", shape: Optional[str] = None,
             variant: Optional[str] = None, digests: bool = True,
             check_shapes: bool = True,
             gen_cap: Optional[int] = None,
             recipe_data=False, infile: Optional[dict] = None) -> PlanLaunch:
    """Evaluate the plan for ``kernel`` -> :class:`PlanLaunch`; ``workdir`` receives
    ``resolved.json`` and ``inputs.h5`` (caller-owned). ``shape`` and ``variant``
    (docs/PLAN_TASKS.md) pick bindings; ``digests=False`` skips fill digests; ``check_shapes=False``
    skips the other shapes; ``gen_cap`` replaces the generated-fill cap. ``recipe_data`` leaves the
    fills only the worker draws (plan_task.WORKER_RECIPE_DATA) to the worker as recipes: True every
    one, a sequence of fill names those only, False none (each is drawn here and ships as bytes).
    ``infile`` is the kernel's in-file layer (:func:`infile_layer`), under the plan file, or the
    whole plan when ``path`` is None. Raises :class:`PlanFileError` in the plan's own words."""
    from . import plan_eval
    from .launch.wire import wire_from_resolved
    if path is None and infile is None:
        raise PlanFileError("no plan: give --plan-file K.TOML, or a #plan comment above the kernel")
    where = plan_label(path, infile)
    if path is not None:
        _require_toml(path)
        path = os.path.abspath(path)
        plan_dir = os.path.dirname(path)
    else:
        plan_dir = os.path.dirname(os.path.abspath(source))
    name = _name_of(source)
    cfg = _cfg(workdir, plan_dir, name, source, arch)
    parses: dict = {}
    meta = _signature_meta(cfg, name, cubin_path, kernel, source, includes,
                           verb, parses)
    params = [{"name": p.get("name"), "kind": p.get("kind"),
               "elem": p.get("elem"), "role": p.get("role"),
               "count": p.get("count"), "value": p.get("value"),
               "lanes": p.get("lanes"), "type": p.get("type"), "param": i,
               **({"tag": True} if p.get("tag") else {}),
               **({plan_eval.NAME_UNKNOWN: p[plan_eval.NAME_UNKNOWN]}
                  if p.get(plan_eval.NAME_UNKNOWN) else {})}
              for i, p in enumerate(meta)]
    from .launch.roots import allowed_roots
    from .sasspatch import _MAX_BUF_ELEMS, _MAX_GEN_BUF_BYTES
    out_h5 = os.path.join(workdir, "plan.inputs.h5")
    # with no plan file, the evaluator reads the in-file layer alone (a path that is not there)
    job = {"plan_path": path or os.path.join(workdir, "plan.toml"), "format": "toml", "params": params,
           "out_json": os.path.join(workdir, "plan.resolved.json"),
           "out_h5": out_h5, "h5_rel": os.path.basename(out_h5),
           "gen_buf_max_bytes": int(gen_cap or _MAX_GEN_BUF_BYTES),
           "shape": shape, "variant": variant, "digests": bool(digests),
           "check_shapes": bool(check_shapes),
           # a JSON value: the sandboxed evaluator reads the job from stdin
           "recipe_data": (recipe_data if isinstance(recipe_data, bool)
                           else sorted(recipe_data or ())),
           "h5_roots": [os.path.realpath(r) for r in allowed_roots(cfg)],
           "h5_max_elems": int(_MAX_BUF_ELEMS),
           "plan_dir": plan_dir, "header_dirs": [plan_dir],
           "h5py_where": f"in the Python lineinfo-split runs under "
                         f"({sys.executable}): install it there (pip install "
                         "h5py) to read the plan's h5 datasets and arrays"}
    if infile is not None:
        job["infile"] = dict(infile)
    try:
        out = plan_eval.evaluate(job)
    except plan_eval.PlanError as e:
        raise PlanFileError(f"{where}: {e.stage}: {e}") from None
    except MemoryError:
        raise PlanFileError(f"{where}: the plan's buffers do not fit in memory "
                            "on this host; shrink the counts") from None
    if not out.get("ok"):
        raise PlanFileError(f"{where}: {out.get('stage')}: {out.get('error')}")
    resolved = out["resolved"]
    try:
        # inputs.h5 sits in workdir, the "plan dir" for bare basenames; worker-recipe rows are no
        # serve fill, so the wire derives a default and args_spec puts the recipe back in
        # (_with_worker_recipes)
        wire = wire_from_resolved(_without_worker_recipes(resolved), workdir)
    except ValueError as e:
        raise PlanFileError(f"{where}: {e}") from None
    per = ((wire.get("input") or {}).get("per_buffer") or {})
    for pi, fill in per.items():
        if isinstance(fill, dict) and fill.get("pattern") in plan_eval.SM_MAP_FILLS:
            raise _sm_side_refusal(f"{where}: parameter {pi}")
    # page_side / side_hash need no step here: the worker measures them and captures verify
    # (docs/LAUNCH_PLAN.md §1.6b)
    notes = [str(n) for n in (resolved.get("notes") or [])]
    return PlanLaunch(path=path or where, kernel=kernel, source=source, name=name,
                      cfg=cfg, resolved=resolved, wire=wire,
                      cubin_path=cubin_path, notes=notes, parses=parses)


def _worker_caps() -> dict:
    """Worker buffer caps for the resolvers' ``caps`` argument: one generated buffer up to
    ``seed_patterns.MAX_EXPAND_BYTES``, no total (the worker judges, docs/PLAN_TASKS.md §2).
    An argument, never a swapped global."""
    return {"gen_bytes": _worker_gen_cap(), "total_bytes": 1 << 62}


def _worker_gen_cap() -> int:
    from .plan_eval import _seed_patterns_mod
    return int(_seed_patterns_mod("the worker's cap").MAX_EXPAND_BYTES)


def _without_worker_recipes(resolved: dict) -> dict:
    from .plan_eval import WORKER_RECIPE
    rows = resolved.get("args") or []
    if not any((a.get("fill") or {}).get("pattern") == WORKER_RECIPE
               for a in rows):
        return resolved
    out = dict(resolved)
    out["args"] = [{k: v for k, v in a.items() if k != "fill"}
                   if (a.get("fill") or {}).get("pattern") == WORKER_RECIPE
                   else a for a in rows]
    return out


#: a buffer row's keys that say how its bytes are made; a worker-recipe row replaces every one
_FILL_ROW_KEYS = ("init", "seed_bytes", "seed", "salt", "value", "fill_params", "fast", "wrap",
                  "fill_digest", "fill_sha256")


def _worker_recipe_keys(fill: dict, digests: bool) -> dict:
    """A resolved worker-recipe fill (plan_eval.WORKER_RECIPE) as args_spec keys: ``init``, the
    keys that decide its bytes (``fast`` among them), and with ``digests`` its eval-computed
    digest."""
    keys = {"init": fill["init"]}
    for k in ("seed", "salt", "value", "fill_params", "fast"):
        if k in fill:
            keys[k] = fill[k]
    if digests and fill.get("digest"):
        keys["fill_digest"] = fill["digest"]
    elif digests and fill.get("sha256"):
        # a resolved plan written before digests named their algorithm
        keys["fill_sha256"] = fill["sha256"]
    return keys


def _with_worker_recipes(spec: list, resolved: dict) -> list:
    """``spec`` with every worker-recipe buffer's fill keys taken from its resolved recipe, its
    digest included when the evaluation computed one. evaluate keeps these fills off the wire
    (_without_worker_recipes), so the resolvers leave such a row with the deriver's default fill
    (lis for a float buffer), and without this it would run on those other bytes."""
    from .plan_eval import WORKER_RECIPE
    rows = {int(a["param"]): a for a in resolved.get("args") or []}
    out = []
    for pi, e in enumerate(spec):
        fill = (rows.get(pi) or {}).get("fill") or {}
        if e.get("kind") == "buffer" and fill.get("pattern") == WORKER_RECIPE:
            e = {k: v for k, v in e.items() if k not in _FILL_ROW_KEYS}
            e.update(_worker_recipe_keys(fill, digests=True))
        out.append(e)
    return out


def args_spec(pl: PlanLaunch, *, nthreads: int, verb: str,
              worker_caps: bool = False):
    """ktime / sass-trace: ``(symbol, args_spec)`` built by the serve's resolvers in its ops'
    order; ``worker_caps`` uses the worker's caps."""
    caps = _worker_caps() if worker_caps else None
    from .launch.args import resolve_args
    from .launch.entry import resolve_entry_args
    from .launch.inputs import resolve_inputs, sm_map_in_effective, total_alloc_refusal
    from .launch.layers import (apply_plan_pack, apply_plan_place, apply_plan_tol,
                                bind_plan_tensor_maps, two_tier_refusal)
    w = pl.wire
    _e, symbol, spec, meta, _dims, err = resolve_entry_args(
        pl.cfg, pl.name, pl.cubin_path, pl.kernel, int(nthreads),
        w.get("dims"), stage=verb, parses=pl.parses)
    if err is None:
        # CUtensorMap bindings and [buffers] rows, as the serve's ops bind them (§1.7)
        spec, meta, _unbound, err = bind_plan_tensor_maps(spec, meta, w,
                                                          verb=verb)
    if err is None:
        spec, meta, err = resolve_args(spec, meta, w.get("args"), caps=caps)
    eff = None
    if err is None:
        spec, eff, err = resolve_inputs(spec, meta, w.get("input"), pl.cfg)
    if err is None and sm_map_in_effective(eff):
        raise _sm_side_refusal(pl.path)
    if err is None:
        # before the caps, so a worker-recipe buffer is held to the generated-fill byte cap
        spec = _with_worker_recipes(spec, pl.resolved)
        err = two_tier_refusal(spec, meta, caps)
    if err is None and verb == "ktime":
        from .sasspatch import ktime_compare_error
        for pi, indices in (w.get("ktime_compare") or {}).items():
            try:
                i = int(pi)
            except (TypeError, ValueError):
                raise PlanFileError(f"ktime_compare[{pi!r}]: not a buffer "
                                    "parameter") from None
            if not 0 <= i < len(spec) or spec[i].get("kind") != "buffer":
                raise PlanFileError(f"ktime_compare[{pi}]: not a buffer "
                                    "parameter")
            why = ktime_compare_error(indices, spec[i]["count"],
                                      spec[i].get("read_back", 0))
            if why:
                raise PlanFileError(f"args[{pi}]: {why}")
            spec[i]["ktime_compare"] = list(indices)
    if err is None:
        apply_plan_tol(spec, meta, w.get("tol"))
        note = apply_plan_pack(spec, meta, w.get("pack"), w.get("packs"))
        if note:
            pl.notes.append(str(note))
        err = apply_plan_place(spec, meta, w.get("place"))
    if err is None:
        err = total_alloc_refusal(spec, meta, caps)
    if err is not None:
        raise PlanFileError(f"{pl.path}: {_refusal_text(err)}")
    return symbol, spec


# The bridge: a plan -> run_cubin@1 launches (docs/PLAN_TASKS.md §2).
#: the reply's version; kernelbox.plan_args refuses any other
PLAN_ARGS_FORMAT = "lineinfo-split/plan-args@1"
_VERB_KEYS_NOTE = {
    "bench": "the plan's bench is not a kbox verb's timing: pass --bench",
    "timeout": "the plan's timeout is not carried: pass the verb's timeout",
    "gpu_type": "the plan's gpu picks no GPU for a kbox verb: pass "
                "--gpu-type",
    "h5_every_gpu_on": "the plan's h5_every_gpu is a CUDA Explorer run's .h5 setting: a kbox verb "
                       "checks and returns GPU zero's buffers only"}
_REFUSED_KEYS = ("cluster", "param_bytes", "packs", "launch_attrs")


def _kernel_of(state: dict, source: str, includes) -> str:
    task = state.get("task") if isinstance(state.get("task"), dict) else {}
    if isinstance(task.get("entry"), str) and task["entry"]:
        return task["entry"]
    from .entries import list_global_entries
    try:
        ents = list_global_entries(source, includes=list(includes) or None)
    except Exception as e:
        raise PlanFileError(f"{source}: its kernels could not be listed "
                            f"({type(e).__name__}: {e}); pass --kernel")
    names = sorted({e["name"] for e in ents.get("entries") or []})
    if len(names) != 1:
        raise PlanFileError(f"{source} defines {len(names)} kernels "
                            f"({names}): pass --kernel")
    return names[0]


def _num_sms_of(num_sms, gpu_type, arch, exec_side=None):
    """``(count, where)`` for a symbolic grid from the caller or the GPU catalog, else (None, why).
    Under the plan's ``[exec]`` only the catalog's measured count of one locality domain sizes it:
    a --num-sms count may be the whole GPU's (kbox fills it in from the arch)."""
    if exec_side is not None:
        if not gpu_type:
            return None, ("the plan's [exec] runs on one locality domain, whose SM count comes from "
                          "the GPU catalog by --gpu-type, not from --num-sms: pass --gpu-type, or "
                          "write the grid as numbers (exec_side_num_sms)")
        from .launch.gpu import num_sms_for
        n, why = num_sms_for(gpu_type, exec_side=exec_side)
        return (n, f"catalog:{gpu_type}:domain") if n else (None, why)
    if num_sms is not None:
        if isinstance(num_sms, bool) or not isinstance(num_sms, int) \
                or num_sms < 1:
            raise PlanFileError(f"--num-sms {num_sms!r}: a positive int")
        return int(num_sms), "given"
    if gpu_type:
        from .launch.gpu import num_sms_for
        n, why = num_sms_for(gpu_type)
        return (n, f"catalog:{gpu_type}") if n else (None, why)
    return None, "no --num-sms or --gpu-type names the GPU"


def _dims_arg(v, what: str) -> list:
    parts = v.split(",") if isinstance(v, str) else list(v)
    try:
        vals = [int(str(x).strip()) for x in parts]
    except ValueError:
        raise PlanFileError(f"{what} {v!r}: expected X[,Y[,Z]]") from None
    if not 1 <= len(vals) <= 3 or any(x < 1 for x in vals):
        raise PlanFileError(f"{what} {v!r}: 1-3 positive ints")
    return vals + [1] * (3 - len(vals))


def _launch_of_wire(wire: dict, num_sms, gpu_type, arch, where: str):
    """``(grid, grid_expr, block, smem, cooperative, sms)`` as ints; a symbolic grid is resolved."""
    from . import gridsym
    g = wire.get("grid")
    b = wire.get("block")
    if g is None or b is None:
        missing = [k for k, v in (("grid", g), ("block", b)) if v is None]
        raise PlanFileError(f"{where}: the plan names no "
                            f"{' and no '.join(missing)}: a launch needs both")
    expr, sms = None, None
    try:
        mult, rest = gridsym.split(g)
    except gridsym.GridSymbolError as e:
        raise PlanFileError(f"{where}: grid: {e}") from None
    if mult is not None:
        n, how = _num_sms_of(num_sms, gpu_type, arch, wire.get("exec"))
        if n is None and wire.get("exec") is not None:
            raise PlanFileError(f"{where}: the grid names {gridsym.wire(mult)!r} and {how}")
        if n is None:
            raise PlanFileError(f"{where}: the grid names "
                                f"{gridsym.wire(mult)!r} and {how}: pass "
                                "--num-sms or --gpu-type")
        expr = [gridsym.wire(mult), int(rest[0]), int(rest[1])]
        g = [gridsym.resolve(mult, n), int(rest[0]), int(rest[1])]
        sms = {"num_sms": n, "from": how}
    for k, v in (("grid", g), ("block", b)):
        if not (isinstance(v, list) and len(v) == 3 and all(
                isinstance(x, int) and not isinstance(x, bool) and x >= 1
                for x in v)):
            raise PlanFileError(f"{where}: {k} {v!r} is not three positive "
                                "ints")
    smem = wire.get("shmem") or 0
    if isinstance(smem, bool) or not isinstance(smem, int) or smem < 0:
        raise PlanFileError(f"{where}: smem {smem!r} is not a byte count")
    return g, expr, b, int(smem), bool(wire.get("cooperative")), sms


def _wire_args_spec(spec: list, resolved: dict, digests: bool,
                    where: str, bytes_dir: Optional[str] = None,
                    tag: str = "plan") -> list:
    """The args_spec as ``kernelbox.remote_run`` takes it: worker-recipe rows as recipes,
    byte-shipping rows written to ``bytes_dir`` as zero-padded storage files (``bytes_file`` +
    ``sha256``) or refused, the derived ``read_back`` dropped and a plan ``readback`` kept."""
    from .plan_eval import WORKER_RECIPE
    rows = {int(a["param"]): a for a in resolved.get("args") or []}
    out = []
    for pi, e in enumerate(spec):
        e = dict(e)
        row = rows.get(pi) or {}
        fill = row.get("fill") or {}
        if e.get("kind") == "buffer":
            e.pop("read_back", None)
            if row.get("read_back") is not None:
                e["read_back"] = int(row["read_back"])
            if fill.get("pattern") == WORKER_RECIPE:
                keep = {k: e[k] for k in ("kind", "elem", "count", "read_back",
                                          "hidden") if k in e}
                keep.update(_worker_recipe_keys(fill, digests))
                e = keep
            elif e.get("init") == "bytes" and bytes_dir:
                e = _bytes_row(e, row, pi, bytes_dir, tag)
            elif e.get("init") == "bytes":
                raise PlanFileError(
                    f"{where}: {row.get('name', pi)!r} ships bytes (an h5 "
                    "dataset or an array), and a run_cubin@1 args_spec "
                    "carries none: bind it to a fill recipe, or run the plan "
                    "through lineinfo-split or a serve")
            elif not digests:
                e.pop("fill_sha256", None)
                e.pop("fill_digest", None)
        out.append(e)
    return out


def _bytes_row(e: dict, row: dict, pi: int, out_dir: str, tag: str) -> dict:
    """A byte-shipping input as a file in ``out_dir``: the whole storage, zero-padded as
    ``mcp_exec._seed_bytes`` pads; the kbox verb decides whether it rides inline."""
    from .abi import ELEM_BYTES
    raw = e.get("seed_bytes")
    if not isinstance(raw, (bytes, bytearray)):
        raise PlanFileError(f"parameter {row.get('name', pi)!r}: init 'bytes' "
                            "without its bytes")
    need = int(e["count"]) * ELEM_BYTES[e["elem"]]
    raw = bytes(raw) + b"\0" * (need - len(raw))
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.abspath(os.path.join(out_dir, f"input_{tag}_{pi}.bin"))
    with open(f, "wb") as fh:
        fh.write(raw)
    keep = {k: e[k] for k in ("kind", "elem", "count", "read_back", "hidden")
            if k in e}
    keep.update(init="bytes", bytes_file=f,
                sha256=hashlib.sha256(raw).hexdigest())
    return keep


def _expected_files(pl: PlanLaunch, spec: list, meta, out_dir: str,
                    tag: str) -> dict:
    """``[expected]`` outputs as storage-byte files -> ``{param index: {file, atol, rtol}}``."""
    from .launch.layers import load_expected
    exp = {str(a["param"]): a["expected"] for a in pl.resolved.get("args") or []
           if isinstance(a.get("expected"), dict)}
    if not exp:
        return {}
    wire_exp = {}
    for pi, e in exp.items():
        path = e.get("path")
        if path and os.sep not in path and not os.path.isabs(path):
            cand = os.path.join(pl.cfg.workdir, path)
            path = cand if os.path.isfile(cand) else os.path.join(
                os.path.dirname(pl.path), path)
        wire_exp[pi] = dict(e, path=path)
    loaded, _names, err = load_expected(pl.cfg, wire_exp, spec, meta)
    if err is not None:
        raise PlanFileError(f"{pl.path}: expected: {_refusal_text(err)}")
    rows = [meta[int(pi)]["name"] for pi, ent in loaded.items() if ent.get("set_row")]
    if rows:
        # the kbox verbs judge element by element, which would fail a top-k in another order
        raise PlanFileError(f"{pl.path}: expected: {', '.join(rows)} judge rows as sets (set_row), "
                            "which only CUDA Explorer's run and sweep judge: run the plan there, or "
                            "leave set_row out for an element-by-element reference")
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for pi, ent in loaded.items():
        f = os.path.join(out_dir, f"expected_{tag}_{pi}.bin")
        with open(f, "wb") as fh:
            fh.write(bytes(ent["bytes"]))
        out[str(pi)] = {"file": os.path.abspath(f), "atol": ent["atol"],
                        "rtol": ent["rtol"]}
    return out


_COMPARE_PER_SHAPE = ("k", "rows", "n", "range")


def plan_args(path: Optional[str], *, source: str, kernel: Optional[str] = None,
              cubin: Optional[str] = None, shapes=None,
              variants: bool = False, num_sms: Optional[int] = None,
              gpu_type: Optional[str] = None, arch: Optional[str] = None,
              digests: bool = True, worker_caps: bool = False,
              expected_dir: Optional[str] = None, includes=(),
              grid=None, block=None) -> dict:
    """The plan as run_cubin@1 launches, one per shape: the ``plan-args@1`` document
    ``kernelbox.plan_args`` reads (docs/PLAN_TASKS.md §2). ``shapes``: None (default), "all" or
    names; ``variants`` adds each task variant per shape. Names come from ``source``; ``cubin``
    resolves C++ symbols. ``grid`` / ``block`` outrank every shape's own (request over plan),
    so a replaced symbolic grid needs no SM count. The kernel's in-file ``#plan`` block in ``source``
    is the plan's lowest layer, and the whole plan when ``path`` is None."""
    token = _PARAMS_MEMO.set(_PARAMS_MEMO.get() if _PARAMS_MEMO.get() is not None
                             else {})
    try:
        return _plan_args(path, source=source, kernel=kernel, cubin=cubin,
                          shapes=shapes, variants=variants, num_sms=num_sms,
                          gpu_type=gpu_type, arch=arch, digests=digests,
                          worker_caps=worker_caps, expected_dir=expected_dir,
                          includes=includes, grid=grid, block=block)
    finally:
        _PARAMS_MEMO.reset(token)


def _plan_args(path: Optional[str], *, source: str, kernel, cubin, shapes, variants, num_sms,
               gpu_type, arch, digests, worker_caps, expected_dir, includes, grid,
               block) -> dict:
    from . import plan_eval
    from .abi import resolve_dims
    if path is not None:
        _require_toml(path)
        path = os.path.abspath(path)
    if not os.path.isfile(source):
        raise PlanFileError(f"--source {source}: no such file")
    infile = infile_layer(source, kernel)
    if path is None and infile is None:
        raise PlanFileError(f"no plan: give the TOML plan, or put a #plan comment above the kernel in "
                            f"{source}")
    state = _state(path, infile)
    if kernel is None:
        kernel = _kernel_of(state, source, includes)
        # the kernel a task's entry names, in a source of several, has its own block
        infile = infile_layer(source, kernel)
        state = _state(path, infile)
    label = plan_label(path, infile)
    try:
        names = plan_eval.plan_shape_names(state)
    except plan_eval.PlanError as e:
        raise PlanFileError(f"{label}: {e.stage}: {e}") from None
    task = state.get("task") if isinstance(state.get("task"), dict) else None
    arch = arch or (task or {}).get("arch") or None
    if shapes == "all":
        todo = names or [None]
    elif shapes is None:
        todo = [state.get("default_shape") or names[0]] if names else [None]
    else:
        todo = list(shapes)
        for nm in todo:
            if not names:
                raise PlanFileError(f"{label}: --shape {nm}: the plan has no "
                                    "[shapes] tables")
            if nm not in names:
                raise PlanFileError(f"{label}: --shape {nm}: no such shape "
                                    f"(shapes: {names})")
    explicit = ""
    if path is not None:
        with open(path, encoding="utf-8", newline="") as f:
            explicit = f.read()
    # the plan's identity, as the serve's: the file's sha256 alone when no #plan block is under it
    plan_sha = plan_eval.plan_text_hash(explicit, plan_eval.infile_identity(infile) if infile else None)
    gen_cap = _worker_gen_cap() if worker_caps else None
    root = tempfile.mkdtemp(prefix="lis_plan_args.")
    # the keys the kernel's block takes from the blocks above it, and theirs it leaves out, said as a build says it
    inherited = plan_eval.stack_note(infile, kernel or "", note_explicit(path)) if infile else None
    doc = {"format": PLAN_ARGS_FORMAT,
           "plan": {"path": path, "sha256": plan_sha,
                    **({"infile": {k: infile[k] for k in ("file", "open_line", "close_line")}}
                       if infile else {})},
           **({"infile_plan_inherited": [inherited]} if inherited else {}),
           "source": os.path.abspath(source), "kernel": kernel,
           "symbol": None, "params": None,
           "default_shape": (state.get("default_shape") or names[0])
           if names else None,
           "shapes_all": names, "task": None, "shapes": [], "notes": []}
    try:
        for k, nm in enumerate(todo):
            where = f"{label}" + (f": shape {nm!r}" if nm else "")
            wd = os.path.join(root, f"s{k}")
            os.makedirs(wd, exist_ok=True)
            pl = evaluate(path, kernel=kernel, source=source, workdir=wd,
                          arch=arch or "", cubin_path=cubin,
                          includes=includes, verb="run", shape=nm,
                          digests=digests, check_shapes=False,
                          gen_cap=gen_cap, recipe_data=True, infile=infile)
            for key in _REFUSED_KEYS:
                if pl.resolved.get(key):
                    raise PlanFileError(
                        f"{where}: the plan's {key!r} has no place in a "
                        "run_cubin@1 args_spec: run it through lineinfo-split "
                        "or a serve")
            wire = dict(pl.wire)
            if grid is not None:
                wire["grid"] = _dims_arg(grid, "--grid")
            if block is not None:
                wire["block"] = _dims_arg(block, "--block")
            g, gexpr, b, smem, coop, sms = _launch_of_wire(
                wire, num_sms, gpu_type, arch, where)
            nthreads = g[0] * g[1] * g[2] * b[0] * b[1] * b[2]
            symbol, spec = args_spec(pl, nthreads=nthreads, verb="run",
                                     worker_caps=worker_caps)
            # byte-shipping inputs ride as files beside the [expected] ones
            wire_spec = _wire_args_spec(spec, pl.resolved, digests, where,
                                        bytes_dir=expected_dir,
                                        tag=nm or "plan")
            rows = pl.resolved.get("args") or []
            task_res = pl.resolved.get("task")
            if doc["params"] is None:
                doc["symbol"] = symbol
                doc["params"] = [
                    {"index": int(r["param"]), "name": r["name"],
                     "kind": r["kind"], "elem": r.get("elem"),
                     "ctype": wire_spec[int(r["param"])].get("ctype")
                     if int(r["param"]) < len(wire_spec) else None,
                     "role": r.get("role"),
                     # bound by the plan, or the signature's default (a task refuses that)
                     "bound": r["kind"] not in ("buffer", "tensor_map")
                     and "value" in r
                     or r["kind"] == "buffer" and r.get("fill") is not None
                     or r["kind"] == "tensor_map"
                     and r.get("tensor_map") is not None,
                     "tol": r.get("tol")} for r in rows]
                # the task as stated; per-shape sol counts and comparator ranges ride each shape
                doc["task"] = (dict(task_res, sol={
                    k: v for k, v in (task_res.get("sol") or {}).items()
                    if k in ("peak_bw", "peak_flops", "resident_args")},
                    check=dict(task_res["check"], compare={
                        o: {k: v for k, v in c.items()
                            if k not in _COMPARE_PER_SHAPE}
                        for o, c in task_res["check"]["compare"].items()}))
                    if task_res else None)
                for key, why in _VERB_KEYS_NOTE.items():
                    if pl.resolved.get(key):
                        doc["notes"].append(why)
            role = pl.resolved.get("shape_role") or {}
            ent = {"name": nm, "dims": resolve_dims(pl.wire.get("dims") or {}),
                   "target": bool(role.get("target", False)),
                   "check": role.get("check", "all"),
                   "note": role.get("note", ""),
                   "grid": g, "grid_expr": gexpr, "block": b, "smem": smem,
                   "cooperative": coop, "gpu_count": wire.get("gpu_count", 1),
                   **({"multi_gpu": wire["multi_gpu"]} if "multi_gpu" in wire else {}), "num_sms": sms,
                   # [exec]: the kbox item's exec_side (and exec_supplemental)
                   **({"exec": dict(wire["exec"])} if wire.get("exec") else {}),
                   "args_spec": wire_spec,
                   "fill_shapes": {str(r["param"]): list(r["shape"])
                                   for r in rows if r.get("shape")},
                   "sol": {k: v for k, v in ((task_res or {}).get("sol")
                                             or {}).items()
                           if k not in ("peak_bw", "peak_flops",
                                        "resident_args")},
                   "compare": dict(((task_res or {}).get("check") or {})
                                   .get("compare") or {})}
            if expected_dir:
                meta = [{"name": r["name"]} for r in rows]
                ent["expected"] = _expected_files(pl, spec, meta, expected_dir,
                                                  nm or "plan")
            else:
                ent["expected_names"] = [r["name"] for r in rows
                                         if r.get("expected")]
            if variants and task_res:
                ent["variants"] = {}
                by = {r["name"]: int(r["param"]) for r in rows}
                for v in task_res["check"]["input_variants"]:
                    if not v.get("args"):
                        continue
                    vwhere = f"{where}: variant {v['name']!r}"
                    vd = os.path.join(root, f"s{k}v")
                    os.makedirs(vd, exist_ok=True)
                    pv = evaluate(path, kernel=kernel, source=source,
                                  workdir=vd, arch=arch or "",
                                  cubin_path=cubin, includes=includes,
                                  verb="run", shape=nm, variant=v["name"],
                                  digests=digests, check_shapes=False,
                                  gen_cap=gen_cap, recipe_data=True, infile=infile)
                    _s, vspec = args_spec(pv, nthreads=nthreads, verb="run",
                                          worker_caps=worker_caps)
                    vspec = _wire_args_spec(vspec, pv.resolved, digests,
                                            vwhere)
                    got = {}
                    for a in v["args"]:
                        pi = by[a]
                        if vspec[pi].get("count") != wire_spec[pi].get("count"):
                            raise PlanFileError(
                                f"{vwhere}: {a!r} holds "
                                f"{vspec[pi].get('count')} elements, the "
                                f"shape's buffer {wire_spec[pi].get('count')}: "
                                "a variant rebinds an input's bytes, never "
                                "its size")
                        got[str(pi)] = vspec[pi]
                    ent["variants"][v["name"]] = got
                    shutil.rmtree(vd, ignore_errors=True)
            for n_ in pl.notes:
                if n_ not in doc["notes"]:
                    doc["notes"].append(n_)
            doc["shapes"].append(ent)
            shutil.rmtree(wd, ignore_errors=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return doc
