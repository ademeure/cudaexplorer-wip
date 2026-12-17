"""Shared SASS-edit and run-harness helpers (docs/SASS_EDIT.md). The same-size patcher that
named this module is gone; what remains serves the SASS editors, crossval and the run paths:
the read-only sass-isa solver seam (``solver_root``, ``schema_for_target``,
``_load_assembler``, ...), control-word masks, the nvdisasm oracle text, and the run
harness's launch and argument validators, fill patterns and caps."""
from __future__ import annotations

import base64
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rsi_core import digest
from rsi_core.ctrl import CTRL_FIELDS as _CTRL
# sha256_bytes stamps every RunResult, so a run verdict can be checked against its cubin
from rsi_core.io import sha256_bytes  # noqa: F401
from rsi_core import nvdisasm as _nvd

from . import _extern, abi, page_side
from .abi import ELEM_BYTES as _ELEM_BYTES
from .seed_policy import fill_salt

# legacy aliases for cubin ``.target`` spellings whose schema has a feature suffix: only a
# priority hint, since schema_for_target resolves from what is installed
_SCHEMA_FOR_TARGET = {
    "sm_90": "sm_90a", "sm_90a": "sm_90a",
    "sm_100": "sm_100a", "sm_100a": "sm_100a",
    "sm_103": "sm_103a", "sm_103a": "sm_103a",
    "sm_120": "sm_120a", "sm_120a": "sm_120a",
}

# the control-code layout (bits 105..125) under the schema's field names, which swap the two
# barriers (rsi_core.ctrl); the loaded schema's fields win, this lets masks work without it
DEFAULT_CONTROL_FIELDS: Dict[str, Tuple[int, int]] = {
    "stall": _CTRL["stall"], "y": _CTRL["yield"], "r-bar": _CTRL["wbar"],
    "w-bar": _CTRL["rbar"], "b-mask": _CTRL["wait"], "reuse": _CTRL["reuse"],
}

_NVDISASM_TIMEOUT = 120


class SolverUnavailable(RuntimeError):
    """sass-isa checkout (or its schema for this arch) is missing."""



def control_mask(fields: Optional[Dict[str, Tuple[int, int]]] = None) -> int:
    """128-bit mask covering every declared control field."""
    m = 0
    for start, length in (fields or DEFAULT_CONTROL_FIELDS).values():
        m |= ((1 << length) - 1) << start
    return m





def solver_root(root: Optional[str] = None) -> str:
    return _extern.solver_root(root)


def solver_available(root: Optional[str] = None) -> bool:
    try:
        r = solver_root(root)
    except _extern.Unresolved:
        return False
    return (os.path.isfile(os.path.join(r, "tools", "sass_assemble.py"))
            and os.path.isdir(os.path.join(r, "schemas")))


def available_schema_names(root: Optional[str] = None) -> List[str]:
    """Every valid per-target assembler schema installed in the solver (``sm_<digits>[a|f]?``
    directories holding ``schema.json``): a capability of the checkout, not a baked list."""
    try:
        base = os.path.join(solver_root(root), "schemas")
        names = os.listdir(base)
    except OSError:                    # includes an unresolved checkout
        return []
    return sorted(
        name for name in names
        if re.fullmatch(r"sm_[0-9]+[af]?", name)
        and os.path.isfile(os.path.join(base, name, "schema.json")))


def schema_for_target(target: str, root: Optional[str] = None) -> Optional[str]:
    """Resolve a cubin target to one installed schema, fail-closed: exact name, then a legacy
    alias, then the single suffixed variant of an unsuffixed target (two are ambiguous:
    None)."""
    if not isinstance(target, str):
        return None
    target = target.lower()
    installed = set(available_schema_names(root))
    if target in installed:
        return target
    hinted = _SCHEMA_FOR_TARGET.get(target)
    if hinted in installed:
        return hinted
    if re.fullmatch(r"sm_[0-9]+", target):
        variants = sorted(
            name for name in installed
            if re.fullmatch(re.escape(target) + r"[af]", name))
        if len(variants) == 1:
            return variants[0]
    return None


def schema_provenance(root: Optional[str] = None,
                      schema_name: str = "sm_120a") -> Optional[dict]:
    """Provenance of the encoder's schema: resolved path, mtime and sha256 of its bytes, so
    every assembled or refused word names the exact spec behind it (regenerations change
    encodings)."""
    try:
        path = os.path.join(solver_root(root), "schemas", schema_name, "schema.json")
    except _extern.Unresolved:
        return None
    return _extern.provenance_for_path(path)


_ASM_CACHE: Dict[Tuple[str, str], object] = {}


def _load_assembler(root: str, schema_name: str):
    """Import sass-isa's assembler and load one arch schema (cached) -> ``(module,
    assembler, provenance)``. The provenance is taken at load time and cached with the
    assembler, so a schema regenerated mid-process never stamps its sha on old encodings."""
    key = (root, schema_name)
    if key in _ASM_CACHE:
        return _ASM_CACHE[key]
    tools = os.path.join(root, "tools")
    if not os.path.isfile(os.path.join(tools, "sass_assemble.py")):
        raise SolverUnavailable(f"sass_isa not found at {root} (set SASS_ISA_ROOT or pass solver_root=)")
    schema_path = os.path.join(root, "schemas", schema_name, "schema.json")
    if not os.path.isfile(schema_path):
        raise SolverUnavailable(f"no schema for {schema_name} at {schema_path}")
    # read-only import from the checkout (dont_write_bytecode + samefile guard)
    sass_assemble = _extern.import_from_tools(tools, "sass_assemble", SolverUnavailable)
    prov = schema_provenance(root, schema_name)   # the file about to load
    asm = sass_assemble.load(schema_path)
    _ASM_CACHE[key] = (sass_assemble, asm, prov)
    return _ASM_CACHE[key]



_TARGET_RE = re.compile(r"^\s*\.target\s+(\S+)", re.M)


def _full_disasm_text(cubin_path: str) -> str:
    """Raw oracle text through the door (rsi_core.nvdisasm: capped, admitted, cached by content and
    binary) under KernelScope's nvdisasm bounds (nvtools.nvdisasm_bounds on the run, 120 s and the
    op's budget on the wait for a slot plus the run); exit-zero error text is returned but never
    stored, a timeout propagates, and any other failure raises without a second run."""
    from . import operation_budget as budget_clock
    from .nvtools import nvdisasm_bounds
    vcap_mb, run_s = nvdisasm_bounds(cubin_path)
    try:
        return _nvd.disasm(cubin_path, "-g", "-hex", timeout=budget_clock.left(_NVDISASM_TIMEOUT),
                           run_timeout=run_s, mem_cap=vcap_mb << 20)
    except _nvd.Timeout:
        raise
    except _nvd.Error as e:
        if e.tag == "error-lines" and e.output is not None:
            return e.output
        raise RuntimeError(f"nvdisasm failed ({e.tag}): {e}: {(e.stderr or '').strip()[:500]}") from e


def _cubin_target(disasm_text: str) -> Optional[str]:
    m = _TARGET_RE.search(disasm_text)
    return m.group(1) if m else None




def _control_fields_for(asm) -> Dict[str, Tuple[int, int]]:
    cc = asm.schema.get("control_code") or {}
    fields = cc.get("fields") or {}
    out = {k: (int(v[0]), int(v[1])) for k, v in fields.items()}
    return out or dict(DEFAULT_CONTROL_FIELDS)


# The run-request contract mcp_exec imports: validators, deterministic fills, RunResult.

_ELEM_CTYPES = {
    "f32": ("c_float", float), "f64": ("c_double", float),
    "i32": ("c_int32", int), "u32": ("c_uint32", int),
    "i64": ("c_int64", int), "u64": ("c_uint64", int),
    # narrow integers keep their native widths: widening one misaligns every later parameter
    "i16": ("c_int16", int), "u16": ("c_uint16", int),
    "i8": ("c_int8", int), "u8": ("c_uint8", int),
}
# reduced-precision element codes: seeded via numpy by mcp_exec, accepted by the validator
_ELEM_EXTRA = ("f16", "bf16")
_ELEM_ALL = frozenset(_ELEM_CTYPES) | frozenset(_ELEM_EXTRA)
_MAX_BUF_ELEMS = 1 << 26        # 64 Mi elements: a real embedding table must fit


def _env_bytes_cap(name: str, default: int) -> int:
    """A byte-cap env override, fail-closed: an unparseable value keeps the default and says
    so once on stderr."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    v = _positive_bytes(raw)
    if v is None:
        print(f"kernelscope: ignoring {name}={raw!r} (not a positive "
              f"int); using the default {default}", file=sys.stderr)
        return default
    return v


def _positive_bytes(raw: str) -> Optional[int]:
    """A byte count as the cap knobs take it, a positive int, or None."""
    try:
        v = int(raw)
    except ValueError:
        return None
    return v if v >= 1 else None


def _boundary_bytes_caps(name: str, raw: Optional[str]) -> Dict[str, int]:
    """``boundary=bytes`` pairs joined by commas (``gpu1=17179869184``) -> {boundary: bytes},
    each count read as :func:`_env_bytes_cap` reads one. Fail-closed like it: a pair without ``=``,
    an empty or repeated boundary, or a bad count drops the whole setting and says so once on
    stderr, so a typo never raises a cap, and every boundary keeps the default."""
    if raw is None or not raw.strip():
        return {}
    out: Dict[str, int] = {}
    for pair in raw.split(","):
        b, eq, v = pair.partition("=")
        b, cap = b.strip(), (_positive_bytes(v.strip()) if eq else None)
        if not b or b in out or cap is None:
            print(f"kernelscope: ignoring {name}={raw!r} (want boundary=bytes pairs joined by "
                  "commas, each count a positive int and each boundary named once); every "
                  "boundary keeps the default", file=sys.stderr)
            return {}
        out[b] = cap
    return out


# Two-tier per-buffer cap (docs/RUN_CAPS.md): a recipe fill is a worker-regenerated pattern,
# capped in bytes; value-carrying buffers keep the _MAX_BUF_ELEMS element cap.
_MAX_GEN_BUF_BYTES = _env_bytes_cap("KSCOPE_MAX_GEN_BUF_BYTES", 4 << 30)
# All-buffers allocation cap of one run (2 GiB; a packed plan on a big GPU may raise it). It is read
# here, beside the helper, because the env registry's scan follows a helper only inside its own
# module, and a person's process gets only registered names that are marked.
_RUN_MAX_TOTAL_BYTES = _env_bytes_cap("KSCOPE_RUN_MAX_TOTAL_BYTES", 2 << 30)
# That cap for a run on a named KernelBox boundary, because a B200 holds more than an H100.
# launch/inputs.py:run_total_cap resolves it against the boundary the run goes to.
_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY = _boundary_bytes_caps(
    "KSCOPE_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY",
    os.environ.get("KSCOPE_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY"))

# The two limits an operator may raise for the serve that works for an install's owner
# (docs/RUN_CAPS.md "An operator's raised limits"): the all-buffers cap of a run, and the most
# seconds a run's per-launch timeout and the watchdog asked of KernelBox may be. Neither name is
# marked personal, so neither crosses into a person's process, and
# operator_limits_apply refuses both in a person's backend and in a public serve whatever their
# environment holds. A value under the default never lowers it.
RUN_TIMEOUT_MAX_S = 60.0             # KernelBox's EVAL_TIMEOUT_MAX_S, the watchdog cap of a launch
RUN_TIMEOUT_OPERATOR_MAX_S = 120.0   # KernelBox's EVAL_TIMEOUT_OPERATOR_MAX_S, the most it may be raised to


def _env_run_timeout_max(name: str) -> float:
    """The operator's raised run timeout ceiling, fail-closed like :func:`_env_bytes_cap`: anything
    but a finite number from RUN_TIMEOUT_MAX_S to RUN_TIMEOUT_OPERATOR_MAX_S keeps the default and
    says so once on stderr."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return RUN_TIMEOUT_MAX_S
    try:
        v = float(raw)
    except ValueError:
        v = float("nan")
    if not RUN_TIMEOUT_MAX_S <= v <= RUN_TIMEOUT_OPERATOR_MAX_S:
        print(f"kernelscope: ignoring {name}={raw!r} (not a number of seconds from "
              f"{RUN_TIMEOUT_MAX_S:g} to {RUN_TIMEOUT_OPERATOR_MAX_S:g}); using the default "
              f"{RUN_TIMEOUT_MAX_S:g}", file=sys.stderr)
        return RUN_TIMEOUT_MAX_S
    return v


OPERATOR_RUN_MAX_TOTAL_BYTES = _env_bytes_cap("KSCOPE_OPERATOR_RUN_MAX_TOTAL_BYTES", 0)
OPERATOR_RUN_TIMEOUT_MAX_S = _env_run_timeout_max("KSCOPE_OPERATOR_RUN_TIMEOUT_MAX_S")


def operator_limits_apply() -> bool:
    """Whether this process may use the operator's raised limits: never a person's backend, and
    never a public serve, whose page every signed person reaches."""
    from rsi_core import serve_mode
    return not serve_mode.is_private_backend() and os.environ.get("KSCOPE_PUBLIC", "").strip() != "1"


def run_timeout_max_s() -> float:
    """The most seconds this serve lets a run's or a bench's per-launch ``timeout`` be:
    RUN_TIMEOUT_MAX_S, or the operator's raised ceiling where it applies. The selected KernelBox
    has to take it too (mcp_exec.run_watchdog_cap_s), and every other ask keeps RUN_TIMEOUT_MAX_S."""
    return OPERATOR_RUN_TIMEOUT_MAX_S if operator_limits_apply() else RUN_TIMEOUT_MAX_S
# per-buffer readback cap: the real bound is the result-leg byte budget
# (abi.readback_total_bytes(), at most abi.READBACK_MAX_BYTES); KSCOPE_READBACK_ELEMS is the default,
# never below 65536
_MAX_READBACK = max(65536, abi.READBACK_ELEMS, abi.READBACK_MAX_BYTES)
_MAX_THREADS_TOTAL = 1 << 30    # a runaway-geometry guard (1 << 22 refused real kernels)
_MAX_GRID_DIMS = ((1 << 31) - 1, 65535, 65535)
                                # per-axis device limits (x: the u32 grid bound, as
                                # kernelbox's launch_plan._MAX_DIM)
_MAX_SHMEM = 233472             # the worker's opt-in MAX_DYNAMIC_SHARED_SIZE ceiling
_MAX_SEED = (1 << 31) - 1       # deterministic-fill seed cap


def _is_count(v, lo: int = 0) -> bool:
    """An int, never a bool, of at least ``lo``."""
    return isinstance(v, int) and not isinstance(v, bool) and v >= lo


def grid_over_axis_cap(grid) -> Optional[str]:
    """Why this grid is over a per-axis cap, or None: one sentence for every caller. A
    symbolic X (``"N*num_sms"``) is skipped: only the GPU resolves it."""
    for axis, (g, cap) in enumerate(zip(grid, _MAX_GRID_DIMS)):
        if isinstance(g, str):
            continue
        if g > cap:
            name = "xyz"[axis]
            return (f"grid {list(grid)} exceeds the {name} cap ({cap} blocks on {name})")
    return None


def shmem_over_cap(shmem) -> Optional[str]:
    """Why this dynamic shared-memory size cannot launch, or None (the static opt-in
    ceiling; the device refuses below it in words)."""
    if _is_count(shmem) and shmem <= _MAX_SHMEM:
        return None
    return (f"bad shmem {shmem!r}: dynamic shared-memory bytes must be an int 0..{_MAX_SHMEM}")


def shmem_over_arch_cap(shmem, arch, static_bytes: int = 0) -> Optional[str]:
    """Why a block of ``static_bytes`` + ``shmem`` dynamic shared bytes cannot launch on
    ``arch``, or None: the arch's per-block opt-in maximum (docs/RUN_CAPS.md). An arch with no
    known maximum is None: the GPU decides, nothing is guessed."""
    from .ktime.model import smem_per_block_max
    cap = smem_per_block_max(arch)
    if cap is None or not _is_count(shmem) or shmem + static_bytes <= cap:
        return None
    static = f" + {static_bytes} static" if static_bytes else ""
    return (f"{shmem} dynamic{static} shared-memory bytes exceed {arch}'s per-block "
            f"maximum of {cap} (static + dynamic, opted in)")


def threads_over_cap(grid, block) -> Optional[str]:
    """Why grid x block is over the total-thread cap, or None."""
    total = 1
    for d in (*grid, *block):
        total *= int(d)
    if total > _MAX_THREADS_TOTAL:
        return (f"{total} total threads exceeds this harness's cap ({_MAX_THREADS_TOTAL})")
    return None


# CUDA's per-block caps: 1024 threads, (x, y, z) at most (1024, 1024, 64)
_MAX_BLOCK_THREADS = 1024
_MAX_BLOCK_DIMS = (1024, 1024, 64)


def block_over_cap(block) -> Optional[str]:
    """Why this block cannot launch, or None: the same sentence for the run, the serve gate
    and the plan contract, so a plan shown as good never refuses at the run."""
    bthreads = 1
    for b in block:
        bthreads *= int(b)
    if bthreads > _MAX_BLOCK_THREADS:
        return f"block has {bthreads} threads (max {_MAX_BLOCK_THREADS})"
    # the total bounds x and y already; z has its own, smaller cap
    for axis, (b, cap) in enumerate(zip(block, _MAX_BLOCK_DIMS)):
        if b > cap:
            name = "xyz"[axis]
            return (f"block {list(block)} exceeds the {name} cap ({cap} threads on {name})")
    return None


# Buffer fill patterns: deterministic, so the same (pattern, seed, param index, count) gives
# identical bytes everywhere. zero; lis (the trace's seeding, trace_inputs.seed_array); linspace;
# randn (seeded normal, salted by param index); constant; randbytes (u8 only); and the
# quantized random fills, one storage element each, defined by
# kerneltools.seed_patterns.QUANT_PATTERNS (tests/test_plan_eval_fills.py pins this copy),
# their layout params in ``fill_params``.
_QUANT_FILL_PATTERNS = ("e4m3_randn", "e4m3_randn_scales", "e4m3_uniform",
                        "e2m1_randn", "e2m1_randn_scales", "e2m1_uniform",
                        "q2_randn", "q2_randn_scales", "q2_uniform",
                        "ue8m0", "e5m2",
                        "nvfp4_randn", "nvfp4_randn_scales",
                        "e4m3_f32_randn", "e4m3_f32_randn_scales",
                        "u4_awq", "u4_awq_scales", "u4_awq_zeros")
# the quantized fills whose buffer is not u8, and its element (seed_patterns.QUANT_ELEM)
_QUANT_FILL_ELEM = {"e4m3_f32_randn_scales": "f32",
                    "u4_awq_scales": "bf16", "u4_awq_zeros": "bf16"}
_QUANT_FILL_KEYS = ("std", "lo", "hi", "cols", "block", "group", "pair", "signed", "frac")
#: the quantized params that are bools; the rest are numbers
_QUANT_BOOL_KEYS = ("signed", "frac")
# randn's optional params: N(0, 1) draws times ``std`` plus ``mean``
_RANDN_FILL_KEYS = ("std", "mean")
_FILL_PATTERNS = ("zero", "lis", "linspace", "seq", "randn", "constant",
                  "randbytes", "bits") + _QUANT_FILL_PATTERNS
#: patterns that are u8 only (byte formats have no wider meaning)
# per-buffer DRAM/L2 die-side placement (plan_eval.PLACES, capabilities.run_cubin_place);
# "both" is refused because the echo reports "stripe"
_PLACES = ("side0", "side1", "any", "stripe")

_U8_ONLY_PATTERNS = ("randbytes",) + tuple(
    p for p in _QUANT_FILL_PATTERNS if p not in _QUANT_FILL_ELEM)
#: patterns that take a ``seed``
_SEEDED_PATTERNS = ("randn", "randbytes") + _QUANT_FILL_PATTERNS
#: Fills only the worker draws (plan_task.WORKER_RECIPE_DATA) that an args_spec may carry as a
#: recipe. ktime and sass-trace evaluate their plans with these left to the worker
#: (cli_capture._plan_for), so a uniform input rides as a recipe of about 100 bytes, not as its
#: bytes in every launch of the dispatch. rand is float only, seeded, and takes fast = "mix".
_WORKER_RECIPE_INITS = ("rand",)
_FLOAT_ELEMS = ("f32", "f64", "f16", "bf16")
# optional per-buffer tuning keys ('fast' picks the mix fill or a tile of the random stream, 'wrap'
# cycles the index)
_FILL_TUNING_KEYS = ("fast", "wrap")
# patterns 'fast' applies to (rand takes only "mix")
_FAST_PATTERNS = ("randn", "rand", "randbytes") + tuple(
    p for p in _QUANT_FILL_PATTERNS if not p.startswith("u4_awq"))
#: patterns 'wrap' means something for (seed_patterns.WRAP_PATTERNS)
_WRAP_PATTERNS = ("seq", "linspace")


def _seed_patterns():
    """``kerneltools.seed_patterns``, the worker's own generator (a sanctioned CPU-only
    parity import): local fills take its bytes, so the sides cannot drift."""
    try:
        from kerneltools import seed_patterns
    except ImportError as e:               # absent; a broken tree raises as itself
        raise ValueError("this fill needs kerneltools.seed_patterns on the "
                         f"PYTHONPATH (the worker's own generator) — {e}")
    return seed_patterns


@dataclass
class RunResult:
    """Outcome of one run: ``ok`` only when the kernel launched and synchronized cleanly;
    a failure carries ``code`` (``REFUSED_RUN``), ``reason`` and structured ``detail``."""
    ok: bool
    code: str                    # RAN | REFUSED_RUN
    kernel: str
    reason: str = ""
    detail: dict = field(default_factory=dict)
    launch: dict = field(default_factory=dict)
    cubin_sha256: Optional[str] = None   # submitted bytes, also set on refusals
    # per args_spec position: None, or {"elem", "count", "read_back", "values"} after the run
    outputs: List[Optional[dict]] = field(default_factory=list)
    # printf capture {"text", "truncated"}; None means not captured, never empty
    stdout: Optional[dict] = None
    # the compute-sanitizer report when the run asked for one; None never means clean
    sanitizer: Optional[dict] = None
    worker_cubin_sha256: Optional[str] = None  # worker-session bytes; absent on older workers
    # a hang's salvage: {"timeout_s", "snapshots": [{"phase", "t_s", "buffers"}]}
    salvage: Optional[dict] = None
    # the sha of the cubin with cluster dims appended (``cubin_sha256`` stays the artifact's)
    dispatched_cubin_sha256: Optional[str] = None
    cluster_injected: Optional[dict] = None
    # a pre-launch kernel's record (ktime's GPU-state kernel): {"function", "cubin_sha256",
    # "words"}
    pre_launch: Optional[dict] = None
    # every GPU's copies (a multi-GPU run asked per_gpu): one {"gpu", "outputs"} per GPU, whose
    # outputs list is shaped like ``outputs``, each entry also naming when it was "captured"
    per_gpu: Optional[List[dict]] = None
    # per args_spec position: KernelBox's compare of every element with the dispatch's
    # reference side (``run_cubin_batch_mcp(whole_compare=...)``), or ``{"error": why}`` when
    # it was asked and could not run; None when nothing was asked
    whole_compare: Optional[Dict[int, dict]] = None
    # the determinism check's answer when the run asked for a repeat (mcp_exec._repeat_of):
    # {runs, stable, first_unstable_run, params: {param: {unstable_runs, unstable_words,
    # packed}}, globals: {name: {unstable_runs, unstable_words}}, skipped: [param]}; None when
    # nothing was asked
    repeat: Optional[dict] = None
    # the whole-buffer storage the dispatch used for this item's buffers, "selected" or "full"
    # (mcp_exec's item context, decided from the capabilities read then); None where no
    # dispatch built the item
    readback_storage: Optional[str] = None


def _run_refuse(kernel: str, reason: str, **detail) -> RunResult:
    return RunResult(ok=False, code="REFUSED_RUN", kernel=kernel, reason=reason, detail=detail)


def _validate_launch(launch: dict, kernel: str) -> Tuple[Optional[tuple], Optional[RunResult]]:
    """``(grid, block, shmem, cooperative), None`` or ``None, refusal``; ``cooperative`` is
    a launch mode riding the launch dict."""
    if not isinstance(launch, dict):
        return None, _run_refuse(kernel, "launch must be an object {grid, block, shmem?, cooperative?}")
    unknown = set(launch) - {"grid", "block", "shmem", "cooperative", "grid_expr", "cluster", "gpu_count", "multi_gpu",
                             "exec", "launch_attrs"}
    if unknown:
        return None, _run_refuse(kernel, f"unknown launch keys {sorted(unknown)}"
                                 " (accepted: grid, block, shmem, cooperative,"
                                 " grid_expr, cluster, exec)")
    if launch.get("exec") is not None:
        # the plan's [exec] table: the locality domain whose SMs run the launch
        from .plan_eval import PlanError
        from .plan_launch import exec_table
        try:
            exec_table(launch["exec"])
        except PlanError as e:
            return None, _run_refuse(kernel, str(e))
    # `grid_expr`: the symbolic dim-X the worker resolves; `grid` stays host-resolved, so the
    # expression need only parse here
    gexpr = launch.get("grid_expr")
    if gexpr is not None:
        from .gridsym import GridSymbolError, parse_token
        try:
            mult = parse_token(gexpr)
        except GridSymbolError as e:
            return None, _run_refuse(kernel, str(e))
        if mult is None:
            return None, _run_refuse(
                kernel, f"bad grid_expr {gexpr!r}: it must name a grid "
                        "symbol ('num_sms' or 'N*num_sms')")
    from .plan_eval import resolve_gpu_count
    try:
        resolve_gpu_count(launch)
    except ValueError as e:
        return None, _run_refuse(kernel, str(e))
    coop = launch.get("cooperative", False)
    if not isinstance(coop, bool):
        return None, _run_refuse(kernel, f"bad cooperative {coop!r} (true or "
                                         "false: true asks for a cooperative grid launch)")
    def dim3(v, what):
        if isinstance(v, int):
            v = [v]
        if not (isinstance(v, (list, tuple)) and 1 <= len(v) <= 3
                and all(isinstance(x, int) and x >= 1 for x in v)):
            raise ValueError(f"bad {what} {v!r}: 1-3 positive ints")
        return tuple(list(v) + [1, 1, 1])[:3]
    try:
        grid = dim3(launch.get("grid", 1), "grid")
        block = dim3(launch.get("block", 32), "block")
    except ValueError as e:
        return None, _run_refuse(kernel, str(e))
    shmem = launch.get("shmem", 0)
    over = (shmem_over_cap(shmem) or grid_over_axis_cap(grid) or block_over_cap(block)
            or threads_over_cap(grid, block))
    if over:
        return None, _run_refuse(kernel, over)
    # `cluster`: compile-time cluster dims riding the launch dict
    cl = launch.get("cluster")
    if cl is not None:
        why = cluster_launch_error(cl, grid, coop)
        if why:
            return None, _run_refuse(kernel, why, code=why.split(":")[0])
    return (grid, block, shmem, coop), None


# CUDA's cluster ceiling with the non-portable opt-in
_MAX_CLUSTER_CTAS = 16


def cluster_launch_error(cl, grid, cooperative=False) -> Optional[str]:
    """Why a launch's ``cluster`` is refused, as ``"<code>: words"``, or
    None.  Codes: ``bad_cluster``, ``cluster_grid``."""
    if not (isinstance(cl, (list, tuple)) and len(cl) == 3 and all(_is_count(x, 1) for x in cl)):
        return "bad_cluster: cluster must be [x, y, z] of ints >= 1"
    if cl[0] * cl[1] * cl[2] > _MAX_CLUSTER_CTAS:
        return (f"bad_cluster: cluster {list(cl)} is over {_MAX_CLUSTER_CTAS} CTAs")
    for ax, (g, c) in enumerate(zip(grid, cl)):
        if g % c:
            return (f"cluster_grid: grid {list(grid)} is not a multiple of "
                    f"the cluster {list(cl)} on axis {'xyz'[ax]}")
    return None


def ktime_compare_error(indices, count, read_back=None, *, deferred_count=False) -> Optional[str]:
    """Validate an explicit ktime-only element selection; absent means all."""
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or i < 0 for i in indices)
            or len(set(indices)) != len(indices)):
        return "ktime_compare must be a nonempty list of unique nonnegative integer indices"
    if not (deferred_count and count is None):
        if type(count) is not int or count < 1:
            return "ktime_compare requires a resolved positive buffer count"
        if max(indices) >= count:
            return "ktime_compare index is outside the buffer count"
    if read_back is not None and max(indices) >= read_back:
        return "ktime_compare requires read_back to include every selected index"
    return None


def _validate_tensor_maps(args_spec, kernel: str,
                          allow_unbound: bool = False) -> Optional[RunResult]:
    """The ``tensor_map`` rows: each map, from its ``offset``, stays inside its buffer's
    final bytes (a packed member's offset joins the alignment rule). ``allow_unbound`` lets a
    dry run through with an unbound row; a dispatch never passes it."""
    from rsi_core import tensormap as _tm
    n_params = sum(1 for a in args_spec if isinstance(a, dict) and not a.get("hidden"))
    any_map = False
    for pi, a in enumerate(args_spec):
        if not isinstance(a, dict) or a.get("kind") != "tensor_map":
            continue
        any_map = True
        if "tensor_map" not in a and set(a) == {"kind"}:
            if allow_unbound:
                continue
            return _run_refuse(kernel, f"args_spec[{pi}] is a CUtensorMap "
                               "parameter with no binding — the launch plan "
                               "binds it (tensor_map = <buffer>; "
                               "plan_generate {name, function, format: \"toml\", comments: true} "
                               "lists a tensor_map row's keys)")
        unknown = set(a) - {"kind", "tensor_map", "buffer"}
        if unknown:
            return _run_refuse(kernel, f"args_spec[{pi}]: unknown keys {sorted(unknown)}")
        t = a.get("buffer")
        if not _is_count(t) or t >= len(args_spec) or not isinstance(args_spec[t], dict) \
                or args_spec[t].get("kind") != "buffer":
            return _run_refuse(kernel, f"args_spec[{pi}].buffer must be the index of a buffer row")
        b = args_spec[t]
        pk = b.get("pack")
        base = pk.get("offset", 0) if isinstance(pk, dict) else 0
        if not _is_count(base):
            return _run_refuse(kernel, f"args_spec[{pi}]: its buffer "
                                       f"(args_spec[{t}]) has no valid pack offset")
        nbytes = None
        if isinstance(b.get("count"), int):
            nbytes = b["count"] * _ELEM_BYTES.get(b.get("elem"), 8)
        try:
            _tm.check(a.get("tensor_map"), nbytes, f"args_spec[{pi}]", base_offset=base)
        except _tm.TensorMapError as e:
            return _run_refuse(kernel, str(e))
    if any_map and n_params > _tm.MAX_KERNEL_PARAMS:
        return _run_refuse(kernel, f"{n_params} kernel parameters with a "
                                   "tensor map: the kernelParams launch path holds "
                                   f"at most {_tm.MAX_KERNEL_PARAMS} (WORKER_MAX_KERNEL_PARAMS)")
    return None


#: the whole parameter buffer's ceiling (CUDA 12.1+: 32,764 bytes)
MAX_PARAM_BYTES = 32764
# The MCP boundary refuses a launch step with more params than this, advertised as
# ``capabilities.max_plan_step_params``; a server without the key takes this many.
FALLBACK_STEP_PARAMS = 64
# the worker's own per-step cap, which no advertised cap passes (plan evaluation's check)
WORKER_STEP_PARAMS = 256
PARAM_BYTES_ROW_KEYS = frozenset({"kind", "size", "bytes_b64", "patches",
                                  "launch", "symbol", "cubin_sha256",
                                  "params", "not_pointer_tables"})
PARAM_BYTES_PATCH_KEYS = frozenset({"at", "buffer", "offset", "kind",
                                    "align", "reach", "captured_buffer",
                                    "captured_offset"})


def param_bytes_rows(a: dict) -> int:
    """Step params a ``param_bytes`` row expands into: a bytes row per gap, a ptr row per
    patch."""
    cur, n = 0, 0
    for p in sorted(a.get("patches") or [], key=lambda q: q["at"]):
        if p["at"] > cur:
            n += 1
        n += 1
        cur = p["at"] + 8
    return n + (1 if cur < int(a.get("size") or 0) else 0)


def _validate_param_bytes(args_spec, kernel: str, *,
                          profile: bool = False) -> Optional[RunResult]:
    """The ``param_bytes`` row (docs/IMPORT_BINARY.md §8.5): an imported kernel's captured
    parameter buffer with 8-byte address sites re-pointed at buffer rows, checked again
    against the final sizes at dispatch. ``profile``: capped at :data:`WORKER_STEP_PARAMS`."""
    rows = [pi for pi, a in enumerate(args_spec)
            if isinstance(a, dict) and a.get("kind") == "param_bytes"]
    if not rows:
        return None
    if len(rows) > 1:
        return _run_refuse(kernel, "more than one param_bytes row: the "
                           "captured parameter buffer is ONE row")
    why = (_param_bytes_row_refusal(args_spec, rows[0])
           or _param_rows_cap_refusal(args_spec, rows[0], profile))
    return None if why is None else _run_refuse(kernel, why)


def _param_bytes_row_refusal(args_spec, pi: int) -> Optional[str]:
    a = args_spec[pi]
    unknown = set(a) - PARAM_BYTES_ROW_KEYS
    if unknown:
        return f"args_spec[{pi}]: unknown keys {sorted(unknown)}"
    # nothing before the row may add a parameter: the blob is the buffer from byte 0
    early = [q for q, b in enumerate(args_spec[:pi])
             if not (b.get("kind") == "buffer" and b.get("hidden"))]
    if early:
        return (f"args_spec{early} add kernel parameters before the param_bytes row, whose blob is the "
                "whole parameter buffer from byte 0")
    try:
        blob = base64.b64decode(a.get("bytes_b64") or "", validate=True)
    except (ValueError, TypeError):
        return f"args_spec[{pi}].bytes_b64 is not base64"
    size = a.get("size")
    if not _is_count(size, 1) or size != len(blob) or size > MAX_PARAM_BYTES:
        return (f"args_spec[{pi}]: size {size!r} must be the blob's length ({len(blob)}), 1.."
                f"{MAX_PARAM_BYTES}")
    prm = a.get("params")
    if prm is not None:
        ends = [int(q["offset"]) + int(q["bytes"]) for q in prm if isinstance(q, dict)]
        if not ends or max(ends) != size:
            return (f"args_spec[{pi}]: the last parameter does not end at the blob's {size} bytes")
    pats = a.get("patches")
    if not isinstance(pats, list):
        # a launch with no address replays its bytes as they are
        return f"args_spec[{pi}].patches must be a list"
    prev_end = 0
    for k, p in enumerate(sorted(pats, key=lambda q: q.get("at", -1)
                                 if isinstance(q, dict) else -1)):
        why = _patch_refusal(args_spec, f"args_spec[{pi}].patches[{k}]", p, prev_end, size)
        if why is not None:
            return why
        prev_end = p["at"] + 8
    return None


def _patch_refusal(args_spec, w: str, p, prev_end: int, size: int) -> Optional[str]:
    """One address site: 8-aligned inside the blob, past the previous site, re-pointed at a
    plain buffer row that holds the captured reach."""
    if not isinstance(p, dict):
        return f"{w} must be an object"
    bad = set(p) - PARAM_BYTES_PATCH_KEYS
    if bad:
        return f"{w}: unknown keys {sorted(bad)}"
    at, b, off = p.get("at"), p.get("buffer"), p.get("offset", 0)
    if not _is_count(at, prev_end) or at % 8 or at + 8 > size:
        return (f"{w}: at {at!r} must be a multiple of 8, inside the blob, and past the previous "
                "site (sites never overlap)")
    if not _is_count(b) or b >= len(args_spec) or args_spec[b].get("kind") != "buffer":
        return f"{w}: buffer must be the index of a buffer row"
    if not _is_count(off):
        return f"{w}: offset must be an int >= 0"
    al = p.get("align", 1)
    if not _is_count(al, 1) or al > 256 or al & (al - 1):
        return f"{w}: align must be a power of two 1..256"
    if off % al:
        return (f"{w}: offset {off} is not a multiple of the captured alignment {al} (patch_misaligned)")
    bb = args_spec[b]
    nbytes = int(bb.get("count") or 0) * _ELEM_BYTES.get(bb.get("elem"), 8)
    if isinstance(bb.get("pack"), dict):
        return (f"{w}: a param_bytes patch points at a plain [buffers] row, never a pack member "
                "(pools are ONE buffer, §8.5)")
    reach = p.get("reach", 8)
    if not _is_count(reach):
        return f"{w}: reach must be an int >= 0"
    if off > nbytes or nbytes - off < reach \
            or off < int(p.get("captured_offset") or 0):
        return (f"{w}: buffer {b} ({nbytes} bytes) at offset {off} cannot hold the captured reach "
                f"({p.get('captured_offset') or 0} bytes before "
                f"the site, {reach} from it) (buffer_too_small)")
    return None


def _param_rows_cap_refusal(args_spec, pi: int, profile: bool) -> Optional[str]:
    """The launch parameters the row expands into, plus the ones a tool appends, against the
    step cap: profile_cubin's own, else what every server takes, then the selected server's
    advertised cap."""
    a = args_spec[pi]
    npatch = len(a["patches"])
    tool = sum(1 for b in args_spec[pi + 1:]
               if not (b.get("kind") == "buffer" and b.get("hidden")))
    n = param_bytes_rows(a) + tool
    if profile and n > WORKER_STEP_PARAMS:
        return param_rows_over_cap_msg(
            n, npatch, f"profile_cubin takes at most {WORKER_STEP_PARAMS} "
            "args (kernelbox ncu_run, _MAX_NCU_ARGS)") + " (param_rows_over_cap)"
    if not profile and n > FALLBACK_STEP_PARAMS:
        # mcp_exec imports this module; the server's cap is its to ask
        from .mcp_exec import step_params_cap
        cap, limit = step_params_cap(n)
        if n > cap:
            return (param_rows_over_cap_msg(n, npatch, limit)
                    + (f" (with {tool} parameter(s) a tool appends)" if tool else "")
                    + " (param_rows_over_cap)")
    return None


def param_rows_over_cap_msg(n: int, npatch: int, limit: str) -> str:
    """The words of ``param_rows_over_cap`` without the code; ``limit`` names whose cap."""
    return (f"{npatch} address fields and the bytes between them expand "
            f"into {n} launch parameters; {limit}")


def worker_step_params_limit() -> str:
    """Plan evaluation's ``limit`` words: no server takes more."""
    return (f"no KernelBox server takes more than {WORKER_STEP_PARAMS} per "
            "launch step (the worker's own cap, kernelbox launch_plan."
            "WORKER_MAX_STEP_PARAMS), so this launch cannot be replayed")


def _validate_args_spec(args_spec, kernel: str,
                        allow_unbound_tensor_maps: bool = False
                        ) -> Optional[RunResult]:
    """Tight arg model, refused before the GPU. ``args_spec`` matches the kernel's
    parameters: ``{"kind": "buffer", "elem", "count", "init", "seed", "value",
    "read_back", ...}`` or ``{"kind": "scalar", "ctype", "value"}``."""
    if not isinstance(args_spec, list):
        return _run_refuse(kernel, "args_spec must be a list")
    for pi, a in enumerate(args_spec):
        why = _row_refusal(pi, a)
        if why is not None:
            return _run_refuse(kernel, why)
    # the rules across rows: tensor-map bindings, measured tables, the captured parameter
    # buffer, pack groups
    why = _validate_tensor_maps(args_spec, kernel, allow_unbound=allow_unbound_tensor_maps)
    if why is not None:
        return why
    why_ps = page_side.spec_refusal(args_spec)
    if why_ps is not None:
        return _run_refuse(kernel, why_ps)
    why = _validate_param_bytes(args_spec, kernel)
    if why is not None:
        return why
    why_packs = _pack_groups_refusal(args_spec)
    return None if why_packs is None else _run_refuse(kernel, why_packs)


_BUFFER_KEYS = frozenset({"kind", "elem", "count", "init", "read_back", "seed", "salt", "value",
                          "seed_bytes", "expected", "tol", "shape", "ktime_compare", "nonfinite",
                          "glimpse_only", "digest", "pack", "fill_sha256", "fill_digest",
                          "fill_params", "place", *_FILL_TUNING_KEYS, "hidden",
                          *page_side.SPEC_KEYS, "read_only", "probe", "ptr_offset",
                          "measured_on", "artifact"})
# a buffer KernelBox's worker fills from a staged artifact (put_artifact; launch/inputs.py): no
# bytes here, so its count has the generated-fill byte cap, not the value-carrying one
ARTIFACT_INIT = "artifact"


def _row_refusal(pi: int, a) -> Optional[str]:
    """Why one row cannot launch, or None. tensor_map and param_bytes rows are checked
    across rows, after every row."""
    if not isinstance(a, dict):
        return f"args_spec[{pi}] must be an object"
    kind = a.get("kind")
    if kind == "buffer":
        for check in (_buffer_shape_refusal, _buffer_digest_refusal, _buffer_fill_refusal,
                      _buffer_readback_refusal, _buffer_pack_refusal):
            why = check(pi, a)
            if why is not None:
                return why
        return None
    if kind == "scalar":
        return _scalar_refusal(pi, a)
    if kind in ("tensor_map", "param_bytes"):
        return None
    return (f"args_spec[{pi}]: kind must be 'buffer', 'scalar', 'tensor_map' or 'param_bytes'")


def _scalar_refusal(pi: int, a: dict) -> Optional[str]:
    unknown = set(a) - {"kind", "ctype", "value", "gpu_id", "num_gpu"}
    if unknown:
        return f"args_spec[{pi}]: unknown keys {sorted(unknown)}"
    if a.get("ctype") not in _ELEM_CTYPES:
        return f"args_spec[{pi}]: ctype must be one of {sorted(_ELEM_CTYPES)}"
    for key in ("gpu_id", "num_gpu"):
        if key in a and (a[key] is not True or a["ctype"] not in ("i32", "u32", "i64", "u64")):
            return f"args_spec[{pi}]: {key} must be true on an integer scalar"
    if a.get("gpu_id") and a.get("num_gpu"):
        return f"args_spec[{pi}]: choose either gpu_id or num_gpu"
    v = a.get("value")
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return f"args_spec[{pi}]: value must be a number"
    return None


def _buffer_shape_refusal(pi: int, a: dict) -> Optional[str]:
    """Keys, placement, caller bytes, element, count and its tier's cap, init."""
    unknown = set(a) - _BUFFER_KEYS
    if unknown:
        return f"args_spec[{pi}]: unknown keys {sorted(unknown)}"
    # a placement typo must die here: the worker would run it unplaced, looking like a
    # placement honoured with no effect
    if "place" in a and a["place"] not in _PLACES:
        return (f"args_spec[{pi}]: unknown placement {a['place']!r} — pick from {sorted(_PLACES)}")
    if a.get("init") == "bytes":
        # exact caller-supplied seed bytes, zero-padded to the allocation
        raw = a.get("seed_bytes")
        if not isinstance(raw, (bytes, bytearray)):
            return f"args_spec[{pi}]: init 'bytes' needs seed_bytes"
        nmax = (a.get("count") or 0) * _ELEM_BYTES.get(a.get("elem"), 8)
        if len(raw) > nmax:
            return (f"args_spec[{pi}]: seed_bytes ({len(raw)}) exceed the buffer ({nmax} bytes)")
    elif "seed_bytes" in a:
        return f"args_spec[{pi}]: seed_bytes is only valid with init 'bytes'"
    if (a.get("init") == ARTIFACT_INIT) != ("artifact" in a) or (
            "artifact" in a and not (isinstance(a["artifact"], str)
                                     and re.fullmatch("[0-9a-f]{64}", a["artifact"]))):
        return (f"args_spec[{pi}]: init 'artifact' needs artifact, the 64 lowercase hex digits "
                "put_artifact gave, and artifact needs init 'artifact'")
    if a.get("elem") not in _ELEM_ALL:
        return f"args_spec[{pi}]: elem must be one of {sorted(_ELEM_ALL)}"
    n = a.get("count")
    init = a.get("init", "zero")
    eb = _ELEM_BYTES.get(a.get("elem"), 8)
    if not _is_count(n, 1):
        return f"args_spec[{pi}]: count must be a positive int"
    # two tiers (docs/RUN_CAPS.md): value-carrying data keeps the element cap, a recipe fill
    # a byte cap
    if init == "bytes":
        if n > _MAX_BUF_ELEMS:
            return (f"args_spec[{pi}]: count must be 1..{_MAX_BUF_ELEMS} for a "
                    "real-data (init 'bytes') buffer")
    elif n * eb > _MAX_GEN_BUF_BYTES:
        return (f"args_spec[{pi}]: count {n} x {eb} bytes is over the generated-fill "
                f"byte cap {_MAX_GEN_BUF_BYTES} (KSCOPE_MAX_GEN_BUF_BYTES)")
    if (init not in _FILL_PATTERNS + _WORKER_RECIPE_INITS and init not in ("bytes", ARTIFACT_INIT)
            and init not in page_side.FILLS):
        return (f"args_spec[{pi}]: init must be one of "
                f"{sorted(_FILL_PATTERNS + _WORKER_RECIPE_INITS)}, 'bytes', 'artifact', or "
                f"a measured table {list(page_side.FILLS)}")
    if "ptr_offset" in a:
        # The kernel gets the buffer's address plus this many bytes: the bytes in front are a
        # guard the caller checks after the run (ktime's record, runner.GUARD_BYTES).
        po = a["ptr_offset"]
        if not _is_count(po) or po % 256 or po >= n * eb or "pack" in a:
            return (f"args_spec[{pi}]: ptr_offset must be a multiple of 256 below the buffer's "
                    f"{n * eb} bytes, on an unpacked buffer")
    return None


def _buffer_digest_refusal(pi: int, a: dict) -> Optional[str]:
    """An eval-computed fill digest rides only on a generated fill, well formed."""
    for key in ("fill_sha256", "fill_digest"):
        if key in a and a.get("init", "zero") == "bytes":
            return (f"args_spec[{pi}]: {key} only rides on a generated fill — "
                    "init 'bytes' carries its bytes")
    fs = a.get("fill_sha256")
    if "fill_sha256" in a and not (isinstance(fs, str) and re.fullmatch("[0-9a-f]{64}", fs)):
        return (f"args_spec[{pi}]: fill_sha256 must be 64 lowercase hex chars (the "
                "eval-computed storage-byte sha)")
    if "fill_digest" in a:
        try:
            digest.row_digest(a)
        except ValueError as e:
            return (f"args_spec[{pi}]: fill_digest: {e} (the eval-computed storage-byte digest)")
    return None


def _buffer_fill_refusal(pi: int, a: dict) -> Optional[str]:
    """The fill's element, its params, tuning keys, salt, seed and value."""
    init = a.get("init", "zero")
    if init in _U8_ONLY_PATTERNS and a.get("elem") != "u8":
        return (f"args_spec[{pi}]: init {init!r} is u8 only — a byte pattern "
                "has no meaning in a wider element")
    if init in _QUANT_FILL_ELEM and a.get("elem") != _QUANT_FILL_ELEM[init]:
        return (f"args_spec[{pi}]: init {init!r} is {_QUANT_FILL_ELEM[init]} "
                "only — a quantized format has one storage element")
    if init == "rand" and a.get("elem") not in _FLOAT_ELEMS:
        return (f"args_spec[{pi}]: init 'rand' is float only ({list(_FLOAT_ELEMS)}) — a uniform "
                "[0, 1) stream has no integer meaning")
    why = _fill_params_refusal(pi, a, init)
    if why is not None:
        return why
    for k, allowed in (("fast", _FAST_PATTERNS), ("wrap", _WRAP_PATTERNS)):
        if a.get(k) is None:
            continue
        if init not in allowed:
            return (f"args_spec[{pi}]: {k!r} has no meaning for init {init!r} (inits that take it: "
                    f"{list(allowed)})")
        try:
            sp = _seed_patterns()
            check = sp.check_fast if k == "fast" else sp.wrap_period
            check(init, a[k], f"args_spec[{pi}]")
        except ValueError as e:
            return str(e)
    if "salt" in a:
        if init == "bytes":
            return f"args_spec[{pi}]: salt has no meaning for bytes"
        try:
            fill_salt(init, a, pi)
        except ValueError as e:
            return f"args_spec[{pi}]: {e}"
    if "seed" in a:
        seed = a["seed"]
        if init not in _SEEDED_PATTERNS + _WORKER_RECIPE_INITS:
            return (f"args_spec[{pi}]: seed is only valid with init 'randn', 'randbytes', "
                    "'rand' or a quantized fill")
        if not (_is_count(seed) and seed <= _MAX_SEED):
            return f"args_spec[{pi}]: seed must be an int 0..{_MAX_SEED}"
    return _fill_value_refusal(pi, a, init)


def _fill_params_refusal(pi: int, a: dict, init: str) -> Optional[str]:
    fp = a.get("fill_params")
    if fp is None:
        return None
    if init not in _QUANT_FILL_PATTERNS and init != "randn":
        return (f"args_spec[{pi}]: fill_params only ride on a quantized fill "
                f"({list(_QUANT_FILL_PATTERNS)}) or randn ('std', 'mean')")
    if not isinstance(fp, dict):
        return f"args_spec[{pi}]: fill_params must be an object"
    own = _RANDN_FILL_KEYS if init == "randn" else _QUANT_FILL_KEYS
    bad = sorted(set(fp) - set(own))
    if bad:
        return (f"args_spec[{pi}]: fill_params unknown keys {bad} (accepted: {list(own)})")
    for k, v in fp.items():
        ok = (isinstance(v, bool) if k in _QUANT_BOOL_KEYS else
              (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)))
        if not ok:
            return (f"args_spec[{pi}]: fill_params.{k} must be a "
                    f"{'bool' if k in _QUANT_BOOL_KEYS else 'finite number'}")
    return None


def _fill_value_refusal(pi: int, a: dict, init: str) -> Optional[str]:
    """``value`` belongs to constant (a finite number) and bits (the 32-bit word repeated
    over the storage bytes), and to no other fill."""
    v = a.get("value")
    if init == "constant":
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            return (f"args_spec[{pi}]: value must be a finite number for init 'constant'")
    elif init == "bits":
        if isinstance(v, bool) or not isinstance(v, int):
            return (f"args_spec[{pi}]: value must be an integer for init 'bits' (the "
                    "32-bit word to repeat)")
        if not (-(1 << 31) <= v <= 0xFFFFFFFF):
            return (f"args_spec[{pi}]: value {v} is not a 32-bit word (0..4294967295, or "
                    "-2147483648..-1 for the same bits)")
    elif "value" in a:
        return f"args_spec[{pi}]: value is only valid with init 'constant' or 'bits'"
    return None


def _buffer_readback_refusal(pi: int, a: dict) -> Optional[str]:
    """read_back within the count and the result-leg budget, read at run time (a request may
    carry its own); the element cap follows the byte budget, so a wide dtype must fit it in
    bytes."""
    n = a["count"]
    rb = a.get("read_back", 0)
    budget = abi.readback_total_bytes()
    cap = max(_MAX_READBACK, budget)
    if not (isinstance(rb, int) and 0 <= rb <= min(n, cap)):
        return f"args_spec[{pi}]: read_back must be 0..min(count, {cap})"
    if "ktime_compare" in a:
        why = ktime_compare_error(a["ktime_compare"], n, rb)
        if why:
            return f"args_spec[{pi}]: {why}"
    eb = _ELEM_BYTES.get(a.get("elem"), 8)
    if rb * eb > budget:
        return (f"args_spec[{pi}]: read_back of {rb} {a.get('elem')} elements is {rb * eb} "
                f"bytes, over the result-leg budget {budget} (KSCOPE_READBACK_TOTAL_BYTES, or the "
                "request's readback_bytes)")
    return None


def _buffer_pack_refusal(pi: int, a: dict) -> Optional[str]:
    """A pack member states its group, offset and the group's size, so all are checked
    here; the group as a whole is checked across rows."""
    pk = a.get("pack")
    if pk is None:
        return None
    if a.get("probe"):
        # a pack group ships as one output: a probe member would take it all out of every check
        return (f"args_spec[{pi}] is a probe and a member of pack group "
                f"{pk.get('group') if isinstance(pk, dict) else pk!r}: "
                "a group is ONE buffer, so a probe needs a buffer of its own (probe_conflict)")
    if not isinstance(pk, dict):
        return f"args_spec[{pi}].pack must be an object {{group, offset, bytes}}"
    unknown = set(pk) - {"group", "offset", "bytes"}
    if unknown:
        return (f"args_spec[{pi}].pack: unknown keys {sorted(unknown)} (accepted: group, offset, bytes)")
    g = pk.get("group")
    if not isinstance(g, str) or not g:
        return f"args_spec[{pi}].pack.group must be a non-empty string"
    off = pk.get("offset", 0)
    if not _is_count(off):
        return (f"args_spec[{pi}].pack.offset must be an int >= 0 (a stated byte offset)")
    gb = pk.get("bytes")
    if not _is_count(gb, 1):
        return (f"args_spec[{pi}].pack.bytes must be a positive int (the group's total size)")
    if gb > _MAX_BUF_ELEMS:
        # the group ships as literal bytes: the value-carrying tier
        return (f"args_spec[{pi}].pack.bytes {gb} is over the {_MAX_BUF_ELEMS}-"
                "byte group cap (a pack group ships as literal bytes)")
    n, eb = a["count"], _ELEM_BYTES.get(a.get("elem"), 8)
    if off % eb:
        return (f"args_spec[{pi}].pack.offset {off} is not a multiple of the element size {eb} "
                f"({a.get('elem')})")
    if off + n * eb > gb:
        return (f"args_spec[{pi}]: pack offset {off} + {n} x {eb} bytes "
                f"runs past group {g!r} ({gb} bytes)")
    return None


def _pack_groups_refusal(args_spec: List[dict]) -> Optional[str]:
    """Pack groups across rows: one stated size per group, no two members sharing bytes."""
    groups: Dict[str, list] = {}
    for pi, a in enumerate(args_spec):
        if a.get("kind") == "buffer" and isinstance(a.get("pack"), dict):
            groups.setdefault(a["pack"]["group"], []).append(pi)
    for g, pis in groups.items():
        sizes = sorted({int(args_spec[pi]["pack"]["bytes"]) for pi in pis})
        if len(sizes) > 1:
            return (f"pack group {g!r}: members state different sizes {sizes} — one group, one 'bytes'")
        spans = sorted(
            (int(args_spec[pi]["pack"].get("offset", 0)),
             int(args_spec[pi]["pack"].get("offset", 0))
             + args_spec[pi]["count"]
             * _ELEM_BYTES.get(args_spec[pi].get("elem"), 8),
             pi) for pi in pis)
        for (o1, e1, p1), (o2, e2, p2) in zip(spans, spans[1:]):
            if o2 < e1:
                return (f"pack group {g!r}: members {p1} (bytes {o1}..{e1}) and {p2} "
                        f"(bytes {o2}..{e2}) overlap — pack members must not share bytes")
    return None
