"""/api/trace execution over the KernelBox MCP boundary: the trace runner.

Instrument host-side, compile with host nvcc for the target GPU's arch, then run a 2-step
plan: ``__lis_kbox_attach`` binds the zero-seeded probe buffer, then the traced kernel
appends records, of which only those written cross the wire (``count_prefixed``). A
watchdog kill refuses unless the worker returns a verified salvaged probe.

Start at :func:`run_trace_mcp`; :func:`_trace` is the pipeline, one named phase per step, each
refusing by raising :class:`TraceRefused`. The compile seam and its scans live in trace_scan."""
from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import json
import os
import shutil
import struct
import tempfile
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from rsi_core.elf_sections import STT_FUNC, iter_symtab, sections

from . import abi, entries, kbox_client, mcp_exec, nvtools, splitter, stages, trace, trace_memo
from . import warp_select
from rsi_core import mcp as _mcp
from .clang_setup import validate_defines
from . import page_side as _page_side
from . import launch_attrs as _launch_attrs
from .inline_sass.markerscan import has_marker_loop
from .ktime import preboot as _preboot
from .kbox_client import KboxMcpError
from .mcp_exec import fold_remote
from .mcp_result import (_decode_output, _echo_refusal, _failure_hint, logs_to_stdout,
                         person_limit_of, place_precheck, run_provenance)
from .run_dirs import run_dir
from .trace_inputs import (BUF_TYPES, NP_OF, SCALAR_TYPES, GeneralSeeds, Seeded,
                           buffer_cap_refusal, input_model, record_measured_maps,
                           record_measured_tables, seed_bytes_refusal, seed_heuristic,
                           spec_refusal)
from .trace_scan import (TraceRefused, _compile_scanned, _header_search_refusal,
                         _marker_twin_refusal, _scan_unavailable, _toolchain_refusal,
                         _trace_flags_refusal, _unsupported)


RUNNER_NAME = "kernelbox-mcp"


@dataclasses.dataclass
class ProbeWire:
    """How one probe protocol lays its records out on the wire: ``__lis_probe`` writes
    24-byte ``LisRecord``s, ``__lis_probe_i`` 16-byte ``LisSlot``s indexed by sequence
    number (one 128-bit store a patched kernel can afford). Only the attach kernel, the
    record size and the decode to ``trace._build_records``'s blob differ."""
    attach_src: str
    rec_size: int
    to_blob: Optional[Callable[[bytes, int], bytes]] = None
    name: str = "lis_record@1"
    whole: bool = False
    # a static table's firings, set while decoding; None: the header's count is the total
    total_seen: Optional[int] = None

    def blob(self, body: bytes, n: int) -> bytes:
        """``body`` is exactly ``n`` device records; return the shared blob."""
        return self.to_blob(body, n) if self.to_blob is not None else struct.pack("<I", n) + body


_DEFAULT_CAPACITY = 1 << 22          # records (-DLIS_TRACE_CAPACITY)
# LIS_COUNT_SAT: a counter at the limit has saturated, so its total is unknown, never wrapped
_COUNT_SAT = 1 << 31
_REC_SIZE = 24                       # bytes per LisRecord
_HDR = 16                            # [u32 count | u32 suppressed | pad to 16]
# Inline results fail above ~2 MiB encoded; 1.4 MiB raw bounds incompressible records.
# Count-prefixed truncation is safe; requests have a separate ceiling.
_MAX_TRACE_RETURN_BYTES = 1_400_000
# Volume readback bypasses the inline result ceiling, bounded by this cap.
_MAX_TRACE_VOLUME_RETURN_BYTES = int(os.environ.get(
    "KBOX_TRACE_VOLUME_RETURN_BYTES", str(16 << 20)))


def trace_return_bytes() -> int:
    """The bytes a probe table may bring back inline: ``_MAX_TRACE_RETURN_BYTES``, or where
    nothing comes back through the volume (kbox_client.inline_only: a private workspace, or a
    storeless KernelBox), the volume path's own bound, so a trace returns as much there as it does elsewhere."""
    return (_MAX_TRACE_VOLUME_RETURN_BYTES if kbox_client.inline_only()
            else _MAX_TRACE_RETURN_BYTES)


def whole_table_refusal(pwire: ProbeWire, probe_bytes: int,
                        probe_ret: dict,
                        capability_error: Optional[dict] = None
                        ) -> Optional[dict]:
    """A whole-table probe this return path cannot carry, refused before the launch (it
    would decode to nothing), or None. A capability probe that never answered is named as
    the cause instead. The stage is "capability": both twins built, nothing launched."""
    cap = int(probe_ret["max_bytes"])
    if not pwire.whole or probe_bytes <= cap:
        return None
    if capability_error:
        p = capability_error
        return {"error": "too_big", "stage": "capability", "code": "too_big",
                "reason": (str(p.get("error") or "the KernelBox capability probe failed")
                           + f". With KernelBox's capabilities unread, this "
                           f"{probe_bytes}-byte probe table could only come "
                           f"back inline ({cap} bytes), and it must come back "
                           "whole: fix the above, not the table"),
                **({"hint": p["hint"]} if p.get("hint") else {})}
    path = ("through the worker's volume" if probe_ret.get("mode") == "volume"
            else "inline (this worker offers no volume return)")
    return {"error": "too_big", "stage": "capability", "code": "too_big",
            "reason": (f"the probe table is {probe_bytes} bytes and a trace "
                       f"returns at most {cap} bytes {path}; it must come back whole"),
            "hint": ("trace one warp (warp: 0), fewer blocks, or fewer loop iterations (iters)")}


# Attach is compiled into the traced cubin and launched as step 0.
_ATTACH_SRC = """
// MCP-boundary delegation (mcp_trace.py): bind the probe buffer — an
// ordinary kernelbox OUTPUT buffer passed as this kernel's parameter — to
// the __device__ globals lis_probe.cuh normally gets from lis_trace_init().
// Layout: [u32 count | u32 suppressed | pad to 16][LisRecord * CAPACITY].
// Also RESETS the device first-K counter table: module-load zero-init is
// not enough when a plan reuses the loaded module across launches.
extern "C" __global__ void __lis_kbox_attach(void *p, int warp_sel) {
    __lis_count = (uint32_t *)p;
    __lis_supp = (uint32_t *)p + 1;
    __lis_buf = (LisRecord *)((char *)p + 16);
    __lis_warp_sel = warp_sel;   // >=0: capture that warp only; -1: all
    __lis_sel = nullptr;         // a set of warps binds its table next (__lis_kbox_select,
    __lis_sel_sm = nullptr;      // or __lis_kbox_select_sm for a set by SM)
#if LIS_DEVICE_ITER_CAP > 0
    for (int i = 0; i < LIS_CAP_MAX_WARPS * LIS_CAP_MAX_SUBS; i++)
        __lis_iter_ct[i] = 0u;
#endif
}

// A set of warps (warp_select.py, `warps`): bind the table the probe's gate reads. It is
// its own step after the attach, so a trace without a set launches what it always did.
extern "C" __global__ void __lis_kbox_select(const uint32_t *table) {
    __lis_sel = table;
}

// A set of warps by SM (`warps` with `smids`): the run writes the table's owner words.
extern "C" __global__ void __lis_kbox_select_sm(uint32_t *table) {
    __lis_sel_sm = table;
}
"""


def _salvaged_probe(result: dict) -> Optional[dict]:
    """The probe salvage of a watchdog failure: the read to decode and a livelock / deadlock /
    hang verdict from whether the buffer still changed between live reads."""
    block = result.get("salvage") if isinstance(result, dict) else None
    if not isinstance(block, dict):
        return None
    reads = []
    for snap in block.get("snapshots") or []:
        if not isinstance(snap, dict):
            continue
        entry = next((e for e in snap.get("outputs") or []
                      if isinstance(e, dict) and e.get("index") == 0), None)
        if entry is not None:
            reads.append((snap, entry))
    if not reads:
        errs = "; ".join(str(e) for e in block.get("errors") or [])
        return {"error": "the kernel hung and the watchdog could not read the "
                         "probe buffer" + (f" ({errs})" if errs else "")}
    shas = [e.get("sha256") for s, e in reads if s.get("phase") == "live"]
    verdict = ("hang" if len(shas) < 2 or not all(shas)
               else "livelock" if len(set(shas)) > 1 else "deadlock")
    last = next((e for s, e in reads if s.get("phase") == "after_kill"), reads[-1][1])
    return {"entry": last, "verdict": verdict,
            "timeout_s": block.get("timeout_s"),
            "watchdog": str(result.get("error") or "")[:500],
            "reads": [{"phase": s.get("phase"), "t_s": s.get("t_s"),
                       "sha256": e.get("sha256")} for s, e in reads]}


def available() -> Tuple[bool, Optional[str]]:
    return _mcp.configured()


def _launch_args_desc(kparams: List[dict], outputs: List[dict], params,
                      groups: Dict[int, str]) -> List[dict]:
    """The launch arguments read off the dispatched item, never the intent, so a failure
    report describes the launch that faulted."""
    desc = []
    for pi, kp in enumerate(kparams):
        nm = params[pi][1] if params is not None and pi < len(params) else ""
        rec = {"param": pi, "name": nm or f"p{pi}"}
        if "ptr" in kp:
            elem, _, cnt = str(outputs[kp["idx"]].get("spec", "")).partition(";n=")
            rec.update(kind="buffer", elem=elem, count=int(cnt) if cnt.isdigit() else None)
            if kp["idx"] in groups:
                rec.update(pack_group=groups[kp["idx"]], offset=int(kp.get("offset", 0)))
        elif "tma_desc" in kp:
            d = kp["tma_desc"]
            rec.update(kind="tensor_map", buffer=d.get("index"),
                       dtype=d.get("dtype"), shape=d.get("shape"),
                       box=d.get("box_shape"),
                       **({"offset": d["offset"]} if d.get("offset") else {}))
        else:
            rec.update(kind="scalar", ctype=kp.get("scalar"), value=kp.get("value"))
        desc.append(rec)
    return desc


def _cubin_kernel_symbol(cubin: bytes, kernel: str):
    """Exact symbol for ``kernel``: the extern "C" name or the one unambiguous mangling."""
    try:
        secs = sections(cubin)
        if any(s.name == ".symtab" for s in secs):
            names = [s.name for s in iter_symtab(cubin, secs)
                     if (s.info & 0x0F) == STT_FUNC and s.name]
        else:
            names = []
    except Exception as e:
        return None, f"cubin symbol table unreadable: {e}"
    if kernel in names:
        return kernel, ""
    mangled = [n for n in set(names) if n.startswith(f"_Z{len(kernel)}{kernel}")]
    if len(mangled) == 1:
        return mangled[0], ""
    if not mangled:
        return None, f"no symbol for kernel {kernel!r} in cubin ({names})"
    return None, f"ambiguous symbols for kernel {kernel!r}: {mangled}"


def scanned_prebuilt(provider):
    """Declare ``provider`` (a ``prebuilt`` for ``run_trace_mcp``) as one that builds
    through ``_compile_scanned``, and return it: the scan runs inside the provider, out of
    view, so an undeclared provider is refused."""
    provider.builds_scanned = True
    return provider


class _SourceMode(enum.Enum):
    """Where the traced cubin comes from."""
    PREBUILT = "prebuilt"   # a block trace's provider builds it (scanned_prebuilt)
    TREE = "tree"           # a project tree: target_rel instrumented in a shadow copy
    PLAIN = "plain"         # source_path instrumented here


@dataclasses.dataclass(frozen=True)
class _TraceAsk:
    """One trace request. Its fields are :func:`run_trace_mcp`'s keyword arguments."""
    source_path: str
    kernel: str
    arch: str = "sm_89"
    grid: Tuple[int, int, int] = (1, 1, 1)
    block: Tuple[int, int, int] = (32, 1, 1)
    workdir: Optional[str] = None
    includes: Optional[List[str]] = None
    timeout: float = 5.0
    capacity: Optional[int] = None
    collapse_threshold: int = 256
    collapse_keep: int = 32
    device_iter_cap: Optional[int] = None
    gpu_type: Optional[str] = None
    target_arch: Optional[str] = None
    tree_root: Optional[str] = None
    target_rel: Optional[str] = None
    symbol: Optional[str] = None
    dims: Optional[dict] = None
    finalize_args: Optional[Callable] = None
    pack_groups: Optional[Dict[int, str]] = None
    smem: int = 0
    nvcc_flags: Optional[List[str]] = None
    # the build's {NAME: value} defines: the instrument split parses, and every compile builds, with them
    defines: Optional[Dict[str, Any]] = None
    split_builtin_reads: bool = False
    split_inline_helpers: bool = False
    split_reverted: Optional[List] = None
    warp: Optional[int] = 0
    # a set of warps (warp_select.parse); it replaces ``warp``
    warps: Optional[warp_select.WarpSet] = None
    prebuilt: Optional[Callable] = None
    probe_wire: Optional[ProbeWire] = None
    subexprs: Optional[List[dict]] = None
    source_text: Optional[str] = None
    # (result, inputs, seed expects) -> why the launch did not read its own chip's sm_side map
    verify_execution: Optional[Callable] = None
    dispatch: Optional[Callable] = None
    cooperative: bool = False
    gpu_count: int | str = 1
    multi_gpu: bool | None = None
    # the plan's preferred cluster and L2 launch keys (launch_attrs.py), resolved
    launch_attrs: Optional[dict] = None
    # the plan's ``cluster`` [x, y, z], which the cubins launched here are made to require (_with_cluster)
    cluster: Optional[List[int]] = None

    @property
    def mode(self) -> _SourceMode:
        if self.prebuilt is not None:
            return _SourceMode.PREBUILT
        if self.tree_root is not None and self.target_rel is not None:
            return _SourceMode.TREE
        return _SourceMode.PLAIN

    @property
    def define_tokens(self) -> List[str]:
        """``defines`` as validated tokens (``NAME=value``); the gate refuses invalid ones."""
        return validate_defines(self.defines)[0] or []

    @property
    def nthreads(self) -> int:
        return _dim3(self.grid) * _dim3(self.block)

    @property
    def target_path(self) -> str:
        """``target_rel`` under ``tree_root``: the file a tree trace instruments."""
        return os.path.join(self.tree_root, *self.target_rel.split("/"))

    @property
    def coop(self) -> dict:
        """The cooperative key a step or record carries: only when asked."""
        return {"cooperative": True} if self.cooperative else {}

    @property
    def cluster_record(self) -> dict:
        """The cluster key a launch description or record carries: only when the plan sets one."""
        return {} if self.cluster is None else {"cluster": list(self.cluster)}


def _dim3(d) -> int:
    return d[0] * d[1] * d[2]


@dataclasses.dataclass
class _Source:
    """The traced source once parsed: its parameters and what its compile reads."""
    params: Optional[List[Tuple[str, str]]]    # (type, name) per parameter; None: unparsed
    includes: Optional[List[str]]
    orig_includes: Optional[List[str]] = None  # before instrumentation: the warm build's
    rel_main: Optional[str] = None             # tree: the TU root under tree_root
    split: Optional[object] = None             # the instrument split trace._assemble_trace reads
    shadow: Optional[str] = None               # tree: the instrumented copy of the tree
    shadow_main: Optional[str] = None


@dataclasses.dataclass
class _Binding:
    """How the launch binds the kernel's parameters. Heuristic: spelled pointer and scalar types
    seeded with the lis ramp. General: abi.derive_args finalized by ``finalize_args``, the
    buffers a run of the same plan would get."""
    general: bool
    buffers: List[Tuple[int, str]]             # heuristic: (param index, base type) per pointer
    args_spec: Optional[List[dict]] = None     # general: set once a symbol is known
    params: Optional[List[Tuple[str, str]]] = None
    input_effective: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class _Built:
    cubin: bytes
    symbol: str
    warm_cubin: Optional[bytes]   # the uninstrumented build that warms L2 (l2_start warm)
    capacity: int
    target_arch: str
    cap_table: Optional[Tuple[int, int]] = None     # the device cap's (warps, points), as built


class _Probe(NamedTuple):
    raw: bytes            # the probe buffer as read back: header, then records
    blob: bytes           # trace._build_records's input
    total: int            # firings the kernel made
    saturated: bool       # the running counter hit LIS_COUNT_SAT: the total is a floor


def run_trace_mcp(*args, **kwargs) -> Optional[dict]:
    """Value-trace ``kernel`` of ``source_path`` on a remote GPU, in a directory of its own
    removed after (the parameters are :class:`_TraceAsk`'s).

    The cubin is built for the selected ``gpu_type``'s real arch, since ``cuModuleLoadData``
    does not JIT. ``prebuilt(ctx) -> (cubin, error)`` is the block-trace seam that replaces
    instrument+compile; its provider must be ``scanned_prebuilt``, because the cubin runs.
    ``dispatch(item)`` replaces the boundary call and may be called twice by the stale-staging
    retry. ``split_reverted`` statements are replayed whole so the trace's sub-expressions
    are the artifact's parts."""
    ask = _TraceAsk(*args, **kwargs)
    # the build memo (trace_memo.py), for a plain source only: no test covers it on a tree trace,
    # which compiles a shadow copy of the whole tree
    memo = trace_memo.memo_dir(ask.workdir) if ask.mode is _SourceMode.PLAIN else None
    if ask.workdir is not None:
        with run_dir(ask.workdir) as run:
            return _trace(dataclasses.replace(ask, workdir=run.path), memo)
    own = tempfile.mkdtemp(prefix="lis_mcp_")
    try:
        return _trace(dataclasses.replace(ask, workdir=own), memo)
    finally:
        shutil.rmtree(own, ignore_errors=True)



def _trace(ask: _TraceAsk, memo: Optional[str] = None) -> Optional[dict]:
    """The trace as a pipeline: gate, parse, bind, build, seed, dispatch, check, decode,
    assemble. A phase refuses by raising :class:`TraceRefused`; None is an unparsed kernel.
    ``memo``: the build memo's directory, or None for none."""
    try:
        warm = _gate_request(ask)
        src = _parse_source(ask)
        # finalize_args forces the general ABI: the heuristic one would drop explicit inputs
        general = (ask.dims is not None or ask.symbol is not None or ask.tree_root is not None
                   or ask.finalize_args is not None)
        if src.params is None and not general:
            return None
        binding = _bind_params(src.params, general)
        _refuse_early(ask, src, binding)
        warp = _warp_selection(ask)
        _preboot.start(ask.gpu_type)            # the GPU's boot runs beside the build
        if ask.mode is _SourceMode.TREE:
            _instrument_shadow(ask, src)
        pwire = ask.probe_wire or ProbeWire(_ATTACH_SRC, _REC_SIZE)
        built = _build(ask, src, pwire, warp, warm, memo)
        with stages.span(stages.ITEM):
            enc, seeded = _seed_outputs(ask, src, binding, built, pwire)
            item = _trace_item(ask, built, enc, seeded, warp)
            _add_launch_attrs(ask, enc, seeded, binding, item)
        l2_wire = _finish_item(ask, built, enc, seeded, item)
        launch_desc = {"grid": list(ask.grid), "block": list(ask.block), "smem": int(ask.smem),
                       "nthreads": ask.nthreads, **ask.coop, **ask.cluster_record,
                       "args": _launch_args_desc(seeded.kparams, seeded.outputs, seeded.params,
                                                 seeded.groups_at)}
        _fit_item(enc, item, seeded)
        _preboot.release()                      # the trace's own run keeps the container now
        result, mcp_span = _dispatch_item(ask, built, item)
        try:
            hang = _check_result(ask, binding, built, seeded, l2_wire, result, launch_desc)
            probe = _decode_probe(result, hang, pwire, built.capacity, launch_desc)
            sms = _read_sms(result, hang, seeded, warp)
            t = _trace_document(ask, src, binding, built, seeded, l2_wire,
                                (result, hang, mcp_span), probe, warp)
            if sms is not None:
                t["warps"].update(sms)
            return t
        except TraceRefused as refused:
            # a refusal from the run's result: the kernel launched, unless the worker said it
            # refused first ("ran": False); the trace op keeps its default-launch warning by it
            refused.payload.setdefault("ran", True)
            raise
    except TraceRefused as refused:
        return refused.payload
    finally:
        _preboot.finish()


def _gate_request(ask: _TraceAsk) -> bool:
    """Refusals that need nothing built or parsed -> whether L2 starts warm."""
    from .plan_eval import resolve_gpu_count
    try:
        resolve_gpu_count({"gpu_count": ask.gpu_count, "multi_gpu": ask.multi_gpu})
    except ValueError as e:
        raise TraceRefused.unsupported(str(e)) from None
    if ask.cluster is not None:
        from .sasspatch import cluster_launch_error
        if bad := cluster_launch_error(ask.cluster, ask.grid, ask.cooperative):
            code, _, words = bad.partition(": ")
            raise TraceRefused({"error": "unsupported", "code": code, "reason": f"the plan's cluster: {words}"})
    _toks, bad = validate_defines(ask.defines)
    if bad is not None:
        raise TraceRefused.unsupported(f"the build's defines cannot be traced: {bad}")
    if ask.includes:
        # the caller's include paths, before any read; the compile seam checks every channel again
        bad = _header_search_refusal([a for d in ask.includes for a in ("-I", d)])
        if bad is not None:
            raise TraceRefused(bad)
    warm = mcp_exec.l2_start_state(mcp_exec.l2_start_wire()) == "warm"
    if ask.prebuilt is None:
        return warm
    if warm:
        raise TraceRefused.unsupported("l2_start 'warm' warms L2 with the kernel's normal run, and a block "
                                       "trace builds only instrumented twins (no uninstrumented build of "
                                       "either side): ask full-clean, full-dirty or none")
    if ask.subexprs is None:
        # a prebuilt trace has no instrument split to derive the table from, and a paid
        # launch must not be spent first
        raise TraceRefused.unsupported("a prebuilt trace must supply `subexprs`: with "
                                       "no instrument split there is nothing to derive "
                                       "the sub-expression table from")
    bad = (_trace_flags_refusal(ask.nvcc_flags) or _toolchain_refusal(list(ask.nvcc_flags or [])))
    if bad is not None:
        raise TraceRefused(bad)
    # an explicit True only: a truthy mock attribute does not declare a scanned compile
    if getattr(ask.prebuilt, "builds_scanned", False) is not True:
        raise TraceRefused(_scan_unavailable(
            "a prebuilt trace's cubin is run, so its provider must build "
            "it through the value trace's scanned compile seam "
            "(mcp_trace._compile_scanned) and declare it with "
            "mcp_trace.scanned_prebuilt (builds_scanned); this one does "
            "not, so its compile cannot be shown to have run only what the scan read", fix=""))
    return warm


def _parse_source(ask: _TraceAsk) -> _Source:
    """The kernel's parameters, and (plain mode) its instrumented split. A tree's shadow copy
    waits for the gates (:func:`_instrument_shadow`): it is the costly step."""
    if ask.mode is _SourceMode.PREBUILT:
        # parameter types from a clang-readable twin, never the __sass__ source
        includes = ask.includes
        if includes is None:
            includes = [os.path.dirname(os.path.abspath(ask.source_path))]
        with stages.span(stages.PARSE):
            params = trace._kernel_params(ask.source_path, ask.symbol or ask.kernel, includes, ask.define_tokens)
        return _Source(params=params, includes=includes)
    if ask.mode is _SourceMode.TREE:
        includes = ask.includes if ask.includes is not None else [ask.tree_root]
        rel_main = os.path.relpath(os.path.realpath(ask.source_path),
                                   os.path.realpath(ask.tree_root))
        if rel_main.split(os.sep, 1)[0] == os.pardir:       # "..m.cu" is a name
            raise TraceRefused.unsupported("the TU root must live under tree_root")
        with stages.span(stages.PARSE):
            params = trace._kernel_params(ask.target_path, ask.symbol or ask.kernel, includes,
                                          ask.define_tokens)
        return _Source(params=params, includes=includes, orig_includes=list(includes),
                       rel_main=rel_main)
    stages.progress("instrumenting", f"{ask.kernel}: a probe on every sub-expression")
    with stages.span(stages.INSTRUMENT):
        split, params, includes = trace._prepare_instrumented(
            ask.source_path, ask.kernel, ask.arch, ask.includes,
            split_builtin_reads=ask.split_builtin_reads,
            split_inline_helpers=ask.split_inline_helpers,
            disable_keys=ask.split_reverted, defines=ask.define_tokens, symbol=ask.symbol)
    # the compile seam scans the exact compiled text and headers; a marker loop is known now
    if has_marker_loop(split.output_src):
        raise TraceRefused(_marker_twin_refusal(os.path.basename(ask.source_path),
                                                traced=ask.kernel))
    return _Source(params=params, includes=includes, orig_includes=list(includes or []),
                   split=split)


def _bind_params(params, general: bool) -> _Binding:
    """The heuristic ABI when every spelled type is one it seeds; else the general one,
    since a spelled type cannot resolve a typedef or a reduced-precision element."""
    buffers = []
    for pi, (t, _name) in enumerate(params if not general else ()):
        if t.endswith("*") or "[" in t:
            base = t.replace("const", "").replace("*", "").strip() or "char"
            if base not in BUF_TYPES:
                return _Binding(general=True, buffers=[])
            buffers.append((pi, base))
        elif t not in SCALAR_TYPES:
            return _Binding(general=True, buffers=[])
    return _Binding(general=general, buffers=buffers)


def _finalize_general(ask: _TraceAsk, params, binding: _Binding, sym: str) -> None:
    """``binding``'s spec for ``sym``, finalized by the same ``finalize_args`` pass /api/sassrun
    applies, so a trace runs on a run's buffers."""
    dm = entries.demangle([sym])[sym]
    parsed = entries.parse_demangled(dm) if dm != sym else None
    if parsed is not None:
        ptypes = list(parsed["params"])
        pnames = ([n for _t, n in params] if params and len(params) == len(ptypes)
                  else [""] * len(ptypes))
    elif params is not None:
        # [] is a parsed parameterless kernel; None means parsing failed
        ptypes, pnames = [t for t, _n in params], [n for _t, n in params]
    else:
        raise TraceRefused.unsupported(f"cannot determine parameter types for {ask.kernel!r} (no "
                                       "demangled signature and no source parse)")
    try:
        rdims = abi.resolve_dims(ask.dims)
    except abi.DimError as e:
        raise TraceRefused.unsupported(f"bad dims: {e}") from None
    # tensor-map rows are bound by finalize_args
    spec, meta, why = abi.derive_args(ptypes, pnames, nthreads=ask.nthreads, dims=rdims)
    if why is None and ask.finalize_args is not None:
        spec, binding.input_effective, why = ask.finalize_args(spec, meta)
    if why is not None:
        raise TraceRefused.unsupported(why)
    binding.args_spec, binding.params = spec, list(zip(ptypes, pnames))


def _refuse_early(ask: _TraceAsk, src: _Source, binding: _Binding) -> None:
    """The buffer and seed caps, checked before anything compiles: exactly for the heuristic
    ABI and a pinned symbol, estimated from ``pack_groups`` for a named kernel (rechecked
    once the finalized groups exist)."""
    bad = None
    if binding.general and ask.symbol is not None:
        _finalize_general(ask, src.params, binding, ask.symbol)
        bad = spec_refusal(ask.kernel, binding.args_spec, ask.symbol)
    elif not binding.general:
        bad = buffer_cap_refusal(ask.kernel, len(binding.buffers), set())
        if bad is None:
            why = seed_bytes_refusal(
                ask.kernel,
                [np.dtype(NP_OF[BUF_TYPES[b][0]]).itemsize for _pi, b in binding.buffers],
                max(4096, ask.nthreads))
            bad = None if why is None else _unsupported(why, code="seed_bytes_over_cap")
    elif src.params is not None:
        ptrs = [pi for pi, (t, _n) in enumerate(src.params) if t.endswith("*") or "[" in t]
        packs = {pi: g for pi, g in (ask.pack_groups or {}).items() if pi in ptrs}
        bad = buffer_cap_refusal(ask.kernel, len(ptrs) - len(packs), set(packs.values()))
    if bad is not None:
        raise TraceRefused(bad)


class _Warps(NamedTuple):
    sel: int                                    # the one traced warp's global index, or -1
    total: int                                  # warps in the launch
    asked: Optional[warp_select.WarpSet] = None    # the request's set, checked against the launch

    @property
    def chosen(self) -> Optional[warp_select.WarpSet]:
        """The set the device gate reads its table for: one of two or more warps. A set of one
        warp traces by ``sel``, as ``warp`` does."""
        return self.asked if self.asked is not None and self.sel < 0 else None

    @property
    def rows(self) -> int:
        """How many warps record."""
        if self.chosen is not None:
            return self.chosen.count
        return 1 if self.sel >= 0 else self.total


def _launch_warps(ask) -> Tuple[int, int]:
    """``(blocks in the grid, warps in a block)``."""
    return _dim3(ask.grid), (_dim3(ask.block) + 31) // 32


def _warp_selection(ask: _TraceAsk) -> _Warps:
    """The warps that record. ``warp`` 0 is one complete warp and -1 (or None) is every warp,
    which may overflow the probe; ``warps`` is a set (warp_select.py). A set of one warp is
    that warp, so it traces as ``warp`` does, and it is the only set a block trace is handed
    (the serve resolves it, serve/run/trace.py)."""
    blocks, wpb = _launch_warps(ask)
    warps_total = blocks * wpb
    if ask.warps is not None:
        try:
            chosen = ask.warps.checked(blocks, wpb)
        except warp_select.WarpSelectError as e:
            raise TraceRefused.unsupported(str(e), code=e.code) from None
        # a set by SM is resolved by the run, so it always reads its table
        one = not chosen.smids and chosen.count == 1
        return _Warps(chosen.global_warps(wpb)[0] if one else -1, warps_total, chosen)
    warp_sel = -1 if ask.warp is None else int(ask.warp)
    if warp_sel < -1:
        raise TraceRefused.unsupported("'warp' must be >= -1 (-1 = all warps)")
    if warp_sel >= warps_total:
        raise TraceRefused.unsupported(f"warp {warp_sel} requested but this launch has "
                                       f"{warps_total} warp(s): valid 0..{warps_total - 1}, "
                                       "or -1 for all warps")
    return _Warps(warp_sel, warps_total)


def _instrument_shadow(ask: _TraceAsk, src: _Source) -> None:
    """A tree trace's shadow copy with only ``target_rel`` instrumented; includes now resolve
    there, through the tree's dirs in their order. A kernel defined in a header goes through the
    header's own TU, or the trace captures nothing."""
    shadow = os.path.join(ask.workdir, "shadow_tree")
    stages.progress("instrumenting",
                    f"{ask.kernel}: a probe on every sub-expression, in a copy of the project tree")
    with stages.span(stages.INSTRUMENT):
        if not os.path.isfile(ask.target_path):
            raise TraceRefused.unsupported(f"target file {ask.target_rel!r} not found under the tree")
        try:
            with stages.span(stages.SPLIT):
                split = splitter.split_source(
                    ask.target_path, arch=int("".join(c for c in ask.arch if c.isdigit())) * 10,
                    extra_includes=src.includes, comments=True, instrument=True,
                    instrument_keep=ask.kernel, split_builtin_reads=ask.split_builtin_reads,
                    split_inline_helpers=ask.split_inline_helpers, disable_keys=ask.split_reverted,
                    defines=ask.define_tokens)
        except Exception as e:
            raise TraceRefused.unsupported(f"instrumenting {ask.target_rel!r} failed: "
                                           f"{type(e).__name__}: {e}") from None
        with stages.span("copytree"):
            shutil.rmtree(shadow, ignore_errors=True)
            shutil.copytree(ask.tree_root, shadow)
        with open(os.path.join(shadow, *ask.target_rel.split("/")), "w") as f:
            f.write(split.output_src)
    src.split, src.shadow = split, shadow
    src.shadow_main = os.path.join(shadow, src.rel_main)
    from .verify import into_copy
    src.includes = into_copy(ask.tree_root, shadow, src.includes)


def _resolve_target_arch(ask: _TraceAsk) -> str:
    """The real arch of the selected GPU (the catalog's, unless given); an unsupported GPU
    refuses before anything compiles."""
    target_arch = ask.target_arch
    if target_arch is None:
        try:
            with stages.span("catalog"):
                target_arch = kbox_client.catalog_arch(ask.gpu_type)
        except KboxMcpError as e:
            raise TraceRefused.mcp(e) from None
        if target_arch is None:
            raise TraceRefused.unsupported(f"gpu_type {ask.gpu_type!r} not in the server GPU catalog")
    why = kbox_client.gpu_type_refusal(ask.gpu_type)
    if why is not None:
        raise TraceRefused({"error": "mcp", "stage": "gpu-type", "reason": why})
    return target_arch


def _build(ask: _TraceAsk, src: _Source, pwire: ProbeWire, warp: _Warps, warm: bool,
           memo: Optional[str] = None) -> _Built:
    """The traced cubin, its kernel's symbol and, under l2_start warm, the uninstrumented
    build that warms L2."""
    target_arch = _resolve_target_arch(ask)
    cap = int(ask.capacity) if ask.capacity is not None else _DEFAULT_CAPACITY
    shown = functools.partial(_shown_name, ask.source_path, src.shadow)
    table = None
    if ask.mode is _SourceMode.PREBUILT:
        cubin, cap = _build_prebuilt(ask, pwire, warp.sel, target_arch, cap)
    else:
        # 0 turns the cap off (lis_probe.cuh builds no table)
        table = _cap_table(ask, src, warp.sel, warp.rows) if ask.device_iter_cap else None
        cubin = _build_instrumented(ask, src, target_arch, cap, shown, table, memo)
    if ask.symbol is None:
        sym, why = _cubin_kernel_symbol(cubin, ask.kernel)
        if sym is None:
            raise TraceRefused.unsupported(why)
    elif ask.symbol in _cubin_symbols(cubin):
        sym = ask.symbol
    else:
        raise TraceRefused.unsupported(f"symbol {ask.symbol!r} is not in the instrumented cubin")
    warm_cubin = _build_warm(ask, src, target_arch, shown, sym, memo) if warm else None
    return _Built(cubin=_with_cluster(ask, cubin, sym), symbol=sym,
                  warm_cubin=None if warm_cubin is None else _with_cluster(ask, warm_cubin, sym),
                  capacity=cap, target_arch=target_arch, cap_table=table)


def _with_cluster(ask: _TraceAsk, cubin: bytes, symbol: str) -> bytes:
    """``cubin`` as it launches: its kernel requires the plan's cluster, by the edit a run of the same
    plan makes. Without it a kernel that takes its cluster from the plan runs in clusters of one."""
    if ask.cluster is None:
        return cubin
    from . import cubin_cluster
    try:
        return cubin_cluster.for_dispatch(cubin, symbol, ask.cluster, ask.grid)[0]
    except cubin_cluster.ClusterError as e:
        raise TraceRefused({"error": "unsupported", "code": e.code, "reason": e.message}) from None


def _cubin_symbols(cubin: bytes) -> List[str]:
    try:
        return entries.cubin_symbols(cubin)
    except ValueError as e:
        raise TraceRefused.unsupported(str(e)) from None


def _shown_name(source_path: str, shadow: Optional[str], path: str) -> str:
    """How a compile message names ``path``: as the project does inside a tree's shadow copy,
    else by basename, the plain driver as the source it was made from."""
    if shadow is not None:
        rel = os.path.relpath(os.path.realpath(path), os.path.realpath(shadow))
        if rel.split(os.sep, 1)[0] != os.pardir:
            return rel.replace(".lis_drv.cu", "")
    base = os.path.basename(path)
    return os.path.basename(source_path) if base == "drv_mcp.cu" else base


def _build_prebuilt(ask: _TraceAsk, pwire: ProbeWire, warp_sel: int, target_arch: str,
                    cap: int) -> Tuple[bytes, int]:
    """The provider's cubin and the probe capacity it was built for: a provider may raise
    ``ctx["capacity"]`` (a block table's slot per 8-byte part). Block probes gate the selected
    warp's thread range at compile time: a global load to read it would consume a scoreboard."""
    bt = _dim3(ask.block)
    if warp_sel < 0:
        tid_lo, tid_hi = 0, 0xFFFFFFFF
    else:
        blk, inw = divmod(warp_sel, (bt + 31) // 32)
        tid_lo = blk * bt + inw * 32
        tid_hi = min(tid_lo + 32, blk * bt + bt)
    stages.progress("compiling", f"the traced {ask.kernel} for {target_arch}")
    ctx = {"target_arch": target_arch, "capacity": cap, "workdir": ask.workdir,
           "tid_lo": tid_lo, "tid_hi": tid_hi,
           "attach_src": pwire.attach_src, "nvcc_flags": list(ask.nvcc_flags or []),
           "defines": ask.define_tokens}
    cubin, why = ask.prebuilt(ctx)
    if why is not None:
        raise TraceRefused(why)
    stages.note(cubin_bytes=len(cubin))
    return cubin, int(ctx["capacity"])


# what the value trace's compile adds to the request's flags; no implicit -lineinfo: it tripled
# real cubins and breached the transport
_TRACE_COMPILE = {"lineinfo": False, "opt": "-O3"}


def _compile(ask: _TraceAsk, src_path: str, name: str, target_arch: str, extra: List[str],
             shown, failed: str, tail: str = "", traced: Optional[str] = None,
             memo: Optional[str] = None, lineinfo: bool = False) -> Tuple[bytes, bool]:
    """``src_path`` compiled through the scanned seam into ``workdir/name`` -> ``(the cubin,
    whether it came from the build memo in ``memo`` rather than from nvcc)``; an nvcc failure
    refuses as ``failed`` + nvcc's summary + ``tail``. ``traced``: the kernel the source keeps
    alone (the instrumented copy), which a marker refusal names. ``lineinfo``: add -lineinfo,
    which a trace's own compile leaves out (:data:`_TRACE_COMPILE`)."""
    out = os.path.join(ask.workdir, name)
    how = dict(_TRACE_COMPILE, arch=target_arch, extra=extra + ["-D" + t for t in ask.define_tokens],
               nvcc_flags=list(ask.nvcc_flags or []))
    if lineinfo:
        how["lineinfo"] = True
    kept = None
    if memo is not None:
        try:
            # the run directory and the source's are new on each trace (the serve's private copy)
            kept = trace_memo.Compile(memo, src_path, out, how,
                                      [ask.workdir, os.path.dirname(os.path.abspath(ask.source_path))])
            cubin = kept.load()
        except Exception:                      # noqa: BLE001 — a fault in a cache costs a compile
            kept = cubin = None
        if cubin is not None:
            from rsi_core.io import atomic_write_bytes
            atomic_write_bytes(out, cubin, fsync=False)
            stages.note(trace_memo_hits=1)
            return cubin, True
    seen: dict = {}
    cp, twin = _compile_scanned(src_path, out, shown=shown, traced=traced, seen=seen, **how)
    if twin is not None:
        raise TraceRefused(twin)
    if cp.returncode != 0:
        raise TraceRefused({"error": "compile", "stderr": nvtools.clip_stderr(cp.stderr),
                            "reason": failed + nvtools.compile_error_summary(cp.stderr) + tail})
    with open(out, "rb") as f:
        cubin = f.read()
    if kept is not None:
        try:
            kept.keep(seen, cubin)
        except Exception:                      # noqa: BLE001 — never the trace's own failure
            pass
        stages.note(trace_memo_misses=1)
    return cubin, False


#: how the refusal of an instrumented copy nvcc rejects begins, which a verbatim build's trace
#: reads to keep every statement whole and try again (serve/run/trace.py:verbatim_whole_retry)
INSTRUMENTED_DOES_NOT_COMPILE = "the instrumented copy of the source does not compile"

# The device first-K cap's counter table (lis_probe.cuh __lis_iter_ct) in entries: the attach
# kernel zeroes it from one thread before every launch, so it stays small.
_CAP_TABLE_MAX = 1 << 20
# lis_probe.cuh's default columns: a probe placed by hand in the source (lis_probe.cuh included)
# names its own id, which the split's parts do not count, so the table never has fewer
_CAP_TABLE_MIN_POINTS = 256


def _cap_table(ask: _TraceAsk, src: _Source, warp_sel: int,
               rows: Optional[int] = None) -> Tuple[int, int]:
    """``(warps, points)``: the device cap's counter table for this trace, one row a traced
    warp (``rows``; without it, one for a single selected warp, else one a launched warp), by
    one column a part of the instrument split (a probe's sub id is its part's index), and at
    least the header's default columns. A table past ``_CAP_TABLE_MAX`` refuses, naming the
    ways out."""
    subs = max(_CAP_TABLE_MIN_POINTS, len(src.split.parts or ()))
    if rows is None:
        blocks, wpb = _launch_warps(ask)
        rows = 1 if warp_sel >= 0 else blocks * wpb
    if rows * subs > _CAP_TABLE_MAX:
        fits = _CAP_TABLE_MAX // subs
        raise TraceRefused.unsupported(
            f"the device first-K cap (device_iter_cap {ask.device_iter_cap}) counts each "
            f"(warp, point) in a table, and this trace's {rows} warps by {subs} probe points "
            f"are {rows * subs} entries, past the {_CAP_TABLE_MAX} it holds: trace one warp "
            f"(warp: 0), a set of at most {fits} warps (warps: {{\"blocks\": [...], "
            "\"in_block\": [...]}), or turn the cap off to trace "
            "every warp uncapped (device_iter_cap: 0 on project_trace; leave it out on trace)",
            code="cap_table_too_big", warps=rows, warps_that_fit=fits)
    return rows, subs


def _build_instrumented(ask: _TraceAsk, src: _Source, target_arch: str, cap: int,
                        shown, table: Optional[Tuple[int, int]] = None,
                        memo: Optional[str] = None, lineinfo: bool = False) -> bytes:
    """The instrumented source plus the attach kernel, compiled through the scanned seam. A
    tree's driver sits inside the shadow, so relative includes resolve there."""
    defs = [f"-DLIS_TRACE_CAPACITY={cap}u"]
    if ask.device_iter_cap is not None:
        defs.append(f"-DLIS_DEVICE_ITER_CAP={int(ask.device_iter_cap)}")
    if table is not None:
        defs += [f"-DLIS_CAP_MAX_WARPS={table[0]}", f"-DLIS_CAP_MAX_SUBS={table[1]}"]
    if src.shadow_main is not None:
        dpath = src.shadow_main + ".lis_drv.cu"
        with open(src.shadow_main) as f:
            text = f.read()
    else:
        dpath = os.path.join(ask.workdir, "drv_mcp.cu")
        text = src.split.output_src
    with open(dpath, "w") as f:
        f.write(text + _ATTACH_SRC)
    stages.progress("compiling",
                    f"the instrumented {ask.kernel} for {target_arch} (host nvcc)")
    cubin, from_memo = _compile(ask, dpath, "k.cubin", target_arch,
                                defs + [a for d in src.includes for a in ("-I", d)]
                                + ["-I", trace._RUNTIME], shown,
                                INSTRUMENTED_DOES_NOT_COMPILE + " (host "
                                "nvcc): ", ". If the kernel builds without tracing, the tracer's "
                                "rewrite is at fault: report it with the compiler output in "
                                "'stderr'", traced=ask.kernel, memo=memo, lineinfo=lineinfo)
    # the seam's own NVCC span counts the compile; the attach and kernel entries ship it twice
    stages.note(cubin_bytes=len(cubin), **({} if from_memo else {"nvcc_invocations": 1}))
    return cubin


def instrumented_build(source_path: str, kernel: str, *, arch: str, target_arch: str, workdir: str,
                       includes: Optional[List[str]] = None, nvcc_flags: Optional[List[str]] = None,
                       lineinfo: bool = False) -> Tuple[_Source, str]:
    """CUDA Trace's instrumented build of ``kernel`` in a plain source, compiled as a trace
    compiles it (the default probe capacity, no cap table, no build memo) into ``workdir``, a
    folder that exists -> ``(the parsed source, the cubin's path)``. ``lineinfo`` adds -lineinfo,
    which a trace leaves out, for a copy whose line table maps its SASS to the source. It launches
    nothing, so a tool can compare the build with a plain one without a GPU
    (scripts/feature_sweep/check_ffma.py, tests/test_trace_keeps_fma.py)."""
    ask = _TraceAsk(source_path, kernel, arch=arch, workdir=workdir, target_arch=target_arch,
                    includes=None if includes is None else list(includes), nvcc_flags=nvcc_flags)
    src = _parse_source(ask)
    shown = functools.partial(_shown_name, ask.source_path, src.shadow)
    _build_instrumented(ask, src, target_arch, _DEFAULT_CAPACITY, shown, lineinfo=lineinfo)
    return src, os.path.join(workdir, "k.cubin")


def _build_warm(ask: _TraceAsk, src: _Source, target_arch: str, shown, sym: str,
                memo: Optional[str] = None) -> bytes:
    """The same source and flags without probes or trace defines, compiled from a private
    copy (the live source may have changed since), for the launch that warms L2."""
    stages.progress("compiling", f"the uninstrumented {ask.kernel} for the warm "
                                 f"launch, {target_arch} (host nvcc)")
    inc = list(src.orig_includes or [os.path.dirname(os.path.abspath(ask.source_path))])
    if src.shadow_main is not None:
        # the shadow's target goes back to the tree's text after the instrumented compile
        shutil.copyfile(ask.target_path, os.path.join(src.shadow, *ask.target_rel.split("/")))
        path = src.shadow_main
        from .verify import into_copy
        # the tree's own dirs, none when its build had none: not the main's directory
        inc = into_copy(ask.tree_root, src.shadow, src.orig_includes or [])
    else:
        # a directory of its own, so quoted includes still resolve beside the source's name
        os.makedirs(os.path.join(ask.workdir, "warm_src"), exist_ok=True)
        path = os.path.join(ask.workdir, "warm_src", os.path.basename(ask.source_path))
        shutil.copyfile(ask.source_path, path)
    warm_cubin, from_memo = _compile(ask, path, "k_orig.cubin", target_arch,
                                     [a for d in inc for a in ("-I", d)], shown,
                                     "the source does not compile without its probes for the "
                                     "warm launch (host nvcc): ", memo=memo)
    if sym not in _cubin_symbols(warm_cubin):
        raise TraceRefused.unsupported(f"the uninstrumented build has no symbol {sym!r} to warm L2 with")
    if not from_memo:
        stages.note(nvcc_invocations=2)
    return warm_cubin


def _probe_output(enc, pwire: ProbeWire, cap: int) -> dict:
    """Output 0, the zero-seeded probe buffer. Only the records written come back
    (count_prefixed); through the volume when the worker offers one and the table could pass
    the inline ceiling, a small probe still inline."""
    probe_bytes = _HDR + cap * pwire.rec_size
    ret = {"mode": "inline", "layout": "count_prefixed",
           "header_bytes": _HDR, "record_bytes": pwire.rec_size,
           "max_bytes": trace_return_bytes()}
    if enc.return_volume and probe_bytes > _MAX_TRACE_RETURN_BYTES:
        ret.update(mode="volume",
                   max_bytes=min(probe_bytes, _MAX_TRACE_VOLUME_RETURN_BYTES),
                   inline_up_to=_MAX_TRACE_RETURN_BYTES)
    refused = whole_table_refusal(pwire, probe_bytes, ret, getattr(enc, "capability_error", None))
    if refused is not None:
        raise TraceRefused(refused)
    return {"spec": f"int64;n={probe_bytes // 8}", "seed": {"fill": "zeros"}, "return": ret}


def _seed_outputs(ask: _TraceAsk, src: _Source, binding: _Binding, built: _Built,
                  pwire: ProbeWire) -> Tuple[object, Seeded]:
    """``(encoder, seeded)``: the probe output, then one per buffer (a pack group's once)."""
    try:
        enc = mcp_exec.SeedEncoder(built.symbol)
    except KboxMcpError as e:
        raise TraceRefused.mcp(e) from None
    seeded = Seeded(outputs=[_probe_output(enc, pwire, built.capacity)],
                    seed_expects=[{"source": "zeros"}],
                    n_elem=max(4096, ask.nthreads), params=src.params)
    if not binding.general:
        seed_heuristic(ask.nthreads, enc, binding.buffers, seeded)
        return enc, seeded
    if binding.args_spec is None:
        _finalize_general(ask, src.params, binding, built.symbol)
        # the finalized pack layout and buffer count, before any seed is built
        bad = spec_refusal(ask.kernel, binding.args_spec, built.symbol)
        if bad is not None:
            raise TraceRefused(bad)
    GeneralSeeds(ask.kernel, enc, binding.args_spec, seeded).build(built.target_arch)
    seeded.params = binding.params
    return enc, seeded


def _select_step(ask: _TraceAsk, enc, seeded: Seeded, chosen) -> dict:
    """The step that binds a set of warps: its table is one more seeded buffer, after the
    kernel's own and so the item's last, handed to func_names[2] (``__lis_kbox_select``, or
    ``__lis_kbox_select_sm`` for a set by SM, whose table the run writes and the host reads back,
    :func:`_read_sms`)."""
    raw = chosen.sm_table() if chosen.smids else chosen.table(_launch_warps(ask)[0])
    try:
        wire, exp = enc.seed(raw, out_index=len(seeded.outputs))
    except KboxMcpError as e:
        raise TraceRefused.mcp(e, f"staging the table of traced warps: {e}") from None
    back = {"mode": "inline", "max_bytes": len(raw)} if chosen.smids else {"mode": "none"}
    oi = seeded.add({"spec": f"int32;n={len(raw) // 4}", "seed": wire, "return": back}, exp)
    cap = mcp_exec.worker_max_buffers()
    if cap is not None and len(seeded.outputs) > cap:
        raise TraceRefused.unsupported(
            f"a set of warps ('warps') takes one worker buffer for its table, and "
            f"{ask.kernel!r} already uses {len(seeded.outputs) - 1} of the {cap} a launch may "
            "hold: pack two of the kernel's buffers into a group (the plan's [packs] table), "
            "or trace one warp (warp: N)", code="warps_no_buffer_left", cap=cap)
    return {"kernel": 2, "grid": [1, 1, 1], "block": [1, 1, 1], "smem": 0,
            "params": [{"ptr": "output", "idx": oi}], "clear_outputs": False}


def _trace_item(ask: _TraceAsk, built: _Built, enc, seeded: Seeded, warp: _Warps) -> dict:
    """The run_cubin item: step 0 binds the probe buffer (``__lis_kbox_attach``), a set of
    warps then binds its table (:func:`_select_step`), and the last step runs the traced
    kernel; every entry comes from the one cubin."""
    select = [] if warp.chosen is None else [_select_step(ask, enc, seeded, warp.chosen)]
    item = {
        "cubins": [enc.cubin(built.cubin)] * (2 + len(select)),
        "func_names": [built.symbol, "__lis_kbox_attach"] + (
            ["__lis_kbox_select_sm" if warp.chosen.smids else "__lis_kbox_select"] if select else []),
        "plan": {"steps": [
            {"kernel": 1, "grid": [1, 1, 1], "block": [1, 1, 1], "smem": 0,
             "params": [{"ptr": "output", "idx": 0},
                        {"scalar": "int32", "value": warp.sel}],
             "clear_outputs": False},
            *select,
            {"kernel": 0, "grid": list(ask.grid), "block": list(ask.block),
             "smem": int(ask.smem), "params": seeded.kparams, "clear_outputs": False,
             **ask.coop},
        ]},
        "outputs": seeded.outputs,
        "n": seeded.n_elem,
        "eval_timeout_s": min(max(ask.timeout, 0.1) + 5.0, 60.0),
        "per_step_dispatch": True,
    }
    if ask.multi_gpu is not None:
        item["plan"]["multi_gpu"] = ask.multi_gpu
    item["plan"]["gpu_count"] = ask.gpu_count
    if ask.gpu_count != 1:
        item["per_step_dispatch"] = False
    if seeded.placed_req:
        why = place_precheck(seeded.placed_req, arch=built.target_arch)
        if why is not None:
            raise TraceRefused.unsupported(why)
    return item


def _add_launch_attrs(ask: _TraceAsk, enc, seeded: Seeded, binding: _Binding, item: dict) -> None:
    """The plan's launch attributes on the item, the window naming the output its parameter's
    step param points at; a server without the capability refuses by name."""
    if not getattr(ask, "launch_attrs", None):      # a test's stand-in ask may lack the field
        return
    if why := _launch_attrs.capability_refusal(ask.launch_attrs, enc):
        raise TraceRefused({"error": "unsupported", "code": why[0], "reason": why[1]})
    try:
        item["launch_attrs"] = _item_launch_attrs(ask, seeded, binding)
    except ValueError as e:
        raise TraceRefused({"error": "unsupported", "code": "l2_window_param", "reason": str(e)}) from None


def _item_launch_attrs(ask: _TraceAsk, seeded: Seeded, binding: _Binding) -> Optional[dict]:
    """The item's ``launch_attrs``, or None when the plan sets none."""
    if not getattr(ask, "launch_attrs", None):
        return None
    return _launch_attrs.item_attrs(ask.launch_attrs,
                                    _launch_attrs.args_slot(binding.args_spec, seeded.buf_out))


def _finish_item(ask: _TraceAsk, built: _Built, enc, seeded: Seeded,
                 item: dict) -> Optional[str]:
    """The item's requests beyond the launch: the L2 start the result must echo (returned), the
    warm launch and hang salvage."""
    l2_wire = mcp_exec.l2_start_wire()
    if l2_wire is not None:
        item["l2_start"] = l2_wire
    if built.warm_cubin is not None:
        warm_kernel = len(item["func_names"])
        item["cubins"] = list(item["cubins"]) + [enc.cubin(built.warm_cubin)]
        item["func_names"] = list(item["func_names"]) + [built.symbol]
        item["warm_steps"] = [{
            "kernel": warm_kernel, "grid": list(ask.grid), "block": list(ask.block),
            "smem": int(ask.smem), "params": seeded.kparams, "clear_outputs": False,
            **ask.coop}]
    if mcp_exec.salvage_supported()[0]:
        # two live reads tell a deadlock from a livelock after a watchdog kill
        item["salvage"] = {"outputs": [0], "snapshots": 2, "interval_s": 0.25}
    return l2_wire


def _fit_item(enc, item: dict, seeded: Seeded) -> None:
    """The exact item JSON against the transport ceiling (the cubin ships twice, so a seed-only
    estimate can miss); seeds are staged first as a run's are."""
    try:
        size = enc.fit(item, seeded.outputs, seeded.seed_expects,
                       lambda _words: _refuse_over_ceiling(item, seeded))
    except KboxMcpError as e:
        raise TraceRefused.mcp(e, str(e) if "staging the cubin" in str(e)
                               else f"staging a seed: {e}") from None
    stages.note(item_bytes=size, buffers=len(seeded.outputs) - 1)


def _refuse_over_ceiling(item: dict, seeded: Seeded):
    """An item still over the ceiling once its seeds are staged, with advice by what fills it:
    seed-size advice cannot shrink a cubin-dominated item."""
    size = len(json.dumps(item, separators=(",", ":")))
    cub_kib = sum(len(c) if isinstance(c, str) else len(json.dumps(c))
                  for c in item["cubins"]) // 1024
    seed_kib = sum(len(o.get("seed", {}).get("data_b64", ""))
                   for o in seeded.outputs if isinstance(o.get("seed"), dict)) // 1024
    advice = ("the instrumented cubin (traced kernel only — other kernels in the TU are already "
              "pruned) is what's over budget; reduce the kernel's probe-dense code (e.g. "
              "smaller unroll factors) for tracing" if cub_kib >= seed_kib
              else "shrink buffer dims (or the launch) for tracing")
    raise TraceRefused.unsupported(
        f"encoded trace item is {size // 1024} KiB — over the "
        f"{mcp_exec.max_item_bytes() // 1024} KiB MCP transport ceiling "
        f"(cubins {len(item['cubins'])}x{cub_kib // len(item['cubins'])} KiB + seeds "
        f"{seed_kib} KiB); " + advice)


def _dispatch_item(ask: _TraceAsk, built: _Built, item: dict):
    """``(result, mcp span)``. A staged blob the worker no longer holds, or a staged-cubin
    reference it rejects, is forgotten and the item rewired and sent once more; a second miss is
    the result. ``ask.dispatch`` (a caller's batch) publishes its own progress."""
    if ask.dispatch is None:
        who = _mcp.current_boundary_name() or "the boundary"
        stages.progress("dispatching",
                        f"1 launch on {ask.gpu_type or 'the selected GPU'}: one "
                        f"call to {who}, which queues, runs and returns it")
    for retry in (False, True):
        try:
            with stages.span(stages.MCP) as mcp_span:
                result = (ask.dispatch(item) if ask.dispatch is not None else
                          kbox_client.run_cubin(item, gpu_type=ask.gpu_type,
                                                posture=_mcp.posture()))
        except KboxMcpError as e:
            if retry or not mcp_exec.heal_staging(f"{e} {e.hint or ''}"):
                raise TraceRefused.mcp(e) from None
        else:
            if retry or result.get("ok") is True or not mcp_exec.heal_staging(result):
                return result, mcp_span
        _rewire_cubins(item, built)


def _rewire_cubins(item: dict, built: _Built) -> None:
    """The item's cubins wired again under fresh capabilities, staged when inline would pass
    the transport ceiling."""
    warm = [] if built.warm_cubin is None else [mcp_exec.cubin_wire(built.warm_cubin)]
    # one entry a function name: the traced cubin for each of its own (the kernel, the attach
    # and a set's select), then the warm build's
    own = len(item["func_names"]) - len(warm)
    item["cubins"] = [mcp_exec.cubin_wire(built.cubin)] * own + warm
    if len(json.dumps(item, separators=(",", ":"))) > mcp_exec.max_item_bytes():
        try:
            mcp_exec.stage_inline_cubins(item)
        except KboxMcpError as e:
            raise TraceRefused.mcp(e) from None


def _check_result(ask: _TraceAsk, binding: _Binding, built: _Built, seeded: Seeded,
                  l2_wire: Optional[str], result: dict, launch_desc: dict) -> Optional[dict]:
    """The hang a watchdog salvage describes, or None for a clean launch; every other failure
    and every unconfirmed echo refuses. A salvaged envelope has no echoes: the probe itself
    is the evidence, and its measured tables and its sm_side map's chip are still verified."""
    hang = _salvaged_probe(result) if result.get("ok") is not True else None
    if hang is not None and hang.get("error"):
        raise TraceRefused({"error": "mcp", "stage": "salvage", "reason": hang["error"],
                            "launch": launch_desc})
    if result.get("ok") is not True and hang is None:
        _refuse_failed_launch(ask, result, launch_desc)
    if hang is None:
        # an older worker ignores a key it does not know and answers ok: the echo is the check
        echo = _echo_refusal(result, {
            "seed_expects": seeded.seed_expects, "cooperative": ask.cooperative,
            "gpu_count": ask.gpu_count,
            "tma_offset_maps": seeded.tma_offset_maps, "l2_start": l2_wire,
            "l2_warm": "steps" if built.warm_cubin is not None else None,
            "placed_req": seeded.placed_req, "page_side": seeded.ps_req,
            "launch_attrs": _item_launch_attrs(ask, seeded, binding)})
        if echo is None and ask.verify_execution is not None:
            bad = ask.verify_execution(result, binding.input_effective, seeded.seed_expects)
            echo = None if bad is None else (bad, "sm-side")
    else:
        bad = _page_side.check_result(result, seeded.ps_req, hang=True)
        echo = None if bad is None else (bad, "page-side")
        if echo is None and ask.verify_execution is not None:
            # A salvage echoes no seeds, so a map cannot be confirmed as measured here: the launch
            # is held to the chip its map was sent for, and refused on any other.
            bad = ask.verify_execution(result, binding.input_effective, seeded.seed_expects)
            echo = None if bad is None else (bad, "sm-side")
    if echo is not None:
        raise TraceRefused({"error": "mcp", "stage": echo[1], "reason": echo[0],
                            "launch": launch_desc})
    return hang


def _refuse_failed_launch(ask: _TraceAsk, result: dict, launch_desc: dict):
    """A failed launch with no salvage: the evaluator's page_side refusal, else the worker's
    error with a hint. The report describes the launch as shipped, which may be the cause."""
    ps_why = _page_side.refusal_of(result)
    if ps_why is not None:
        raise TraceRefused({"error": "mcp", "stage": "page-side", "reason": ps_why,
                            "gpu": result.get("gpu"), "launch": launch_desc,
                            "ran": False})        # the worker refused before it launched
    why = result.get("error") or "execution failed"
    hint = _failure_hint(why, cooperative=ask.cooperative, instrumented=True,
                         envelope=result.get("_envelope"),
                         person_limit=person_limit_of(result))
    infra = {k: result[k] for k in ("error_type", "error_code", "retryable", "retry_after_s",
                                    "worker_spawn_s")
             if result.get(k) is not None}
    raise TraceRefused({"error": "mcp", "stage": "exec", "reason": f"{why}{hint}",
                        "gpu": result.get("gpu"), "launch": launch_desc, **infra,
                        # a worker that never started ran nothing (kernelbox WorkerStartError)
                        **({"ran": False} if result.get("error_type") == "WorkerStartError"
                           else {})})


def _decode_probe(result: dict, hang: Optional[dict], pwire: ProbeWire, cap: int,
                  launch_desc: dict) -> _Probe:
    probe = (hang["entry"] if hang is not None else (result.get("outputs") or [{}])[0])
    if not probe.get("data") and probe.get("encoding") != "volume":
        raise TraceRefused({"error": "mcp", "stage": "readback",
                            "reason": "probe buffer came back empty"})
    stages.progress("decoding", "the probe's records")
    with stages.span(stages.DECODE):
        try:
            raw = _decode_output(probe)
        except KboxMcpError as e:
            raise TraceRefused({"error": "mcp", "stage": e.stage,
                                "reason": f"probe readback: {e}", "hint": e.hint,
                                "launch": launch_desc}) from None
        total = int(probe.get("count") or 0)
        if len(raw) >= 4 and total == 0:
            (total,) = struct.unpack_from("<I", raw, 0)
        n = min(total, cap, max(0, (len(raw) - _HDR)) // pwire.rec_size)
        blob = pwire.blob(raw[_HDR:_HDR + n * pwire.rec_size], n)
    stages.note(records=n, probe_bytes=len(raw))
    # running counters saturate; a static table sums its slots' firings instead
    if pwire.total_seen is not None:
        return _Probe(raw, blob, int(pwire.total_seen), False)
    return _Probe(raw, blob, total, total >= _COUNT_SAT)


def _read_sms(result: dict, hang: Optional[dict], seeded: Seeded, warp: _Warps) -> Optional[dict]:
    """What a set by SM resolved to, from the table the run wrote (the item's last output) ->
    ``{"sms": [{smid, blocks, more}], ...}`` for the document's ``warps``, or None without such a
    set. ``one_block_per_sm`` is an assumption the trace checks: an SM that ran a second traced
    block refuses, since the count of warps the caller relied on is wrong. Without it, a block
    that found no place is named (``blocks_dropped``). A launch that did not finish returns no
    table, and the document says the SMs are unread."""
    chosen = warp.chosen
    if chosen is None or not chosen.smids:
        return None
    outputs = result.get("outputs") or []
    oi = len(seeded.outputs) - 1
    if hang is not None or oi >= len(outputs):
        return {"sms": None, "sms_note": "the launch did not finish, so the table that says which "
                                         "block ran on which SM was not read back"}
    try:
        sms = chosen.sm_result(_decode_output(outputs[oi]))
    except (KboxMcpError, warp_select.WarpSelectError) as e:
        raise TraceRefused({"error": "mcp", "stage": "readback", "code": "warps_table_unread",
                            "reason": f"the table of SMs did not read back: {e}"}) from None
    over = [s for s in sms if s["more"] is not None]
    if chosen.one_block_per_sm and over:
        s = over[0]
        raise TraceRefused.unsupported(
            f"one_block_per_sm does not hold for this launch: SM {s['smid']} ran block "
            f"{s['blocks'][0]} and block {s['more']}"
            + (f" (and {len(over) - 1} more of the chosen SMs ran a second block too)" if len(over) > 1 else "")
            + ". No records are returned, because they would be one block's of "
            "several. Trace the blocks by name (warps: {\"blocks\": [...]}), or keep several per "
            "SM (blocks_per_sm: N in place of one_block_per_sm)",
            code="one_block_per_sm_broken", sms=sms)
    idle = [s["smid"] for s in sms if not s["blocks"]]
    # `count` is the places the trace held; `traced` is the warps that took one
    return {"sms": sms, "traced": sum(len(s["blocks"]) for s in sms) * len(chosen.in_block),
            **({"blocks_dropped": [{"smid": s["smid"], "block": s["more"]} for s in over]} if over else {}),
            **({"sms_without_a_block": idle} if idle else {})}


def _trace_document(ask: _TraceAsk, src: _Source, binding: _Binding, built: _Built,
                    seeded: Seeded, l2_wire: Optional[str], ran: tuple, probe: _Probe,
                    warp: _Warps) -> dict:
    """The trace artifact: trace._assemble_trace's document plus what identifies the capture
    (launch, inputs, L2 start, execution). ``ran``: ``(result, hang or None, mcp span)``."""
    result, hang, mcp_span = ran
    traced_path = ask.target_path if ask.mode is _SourceMode.TREE else ask.source_path
    with stages.span(stages.ASSEMBLE):
        t = trace._assemble_trace(src.split, traced_path, ask.kernel, ask.arch, ask.grid,
                                  ask.block, probe.blob, probe.total,
                                  status=1 if hang is not None else 0,
                                  collapse_threshold=ask.collapse_threshold,
                                  collapse_keep=ask.collapse_keep,
                                  runner=RUNNER_NAME, params=seeded.params,
                                  subexprs=ask.subexprs, source_text=ask.source_text)
    t["cubin_arch"] = built.target_arch
    replay = trace.split_replay(src.split, ask.split_reverted)
    if replay is not None:
        t["split_replay"] = replay
    if hang is not None:
        # the salvaged records are the watchdog's frontier; the verdict tells deadlock from livelock
        t["hang"] = {k: v for k, v in hang.items() if k != "entry"}
    if ask.cooperative:
        # the launch mode is part of the capture's identity
        t["cooperative"] = True
    t.update(ask.cluster_record)                # and so is the cluster
    if probe.saturated:
        t["total_saturated"] = True
    t["warp"] = {"selected": warp.sel if warp.sel >= 0 else None, "total": warp.total}
    if warp.asked is not None:
        # the set as asked for, resolved against the launch (a set of one warp is `selected`)
        t["warps"] = warp.asked.describe()
    t["execution"] = run_provenance(result)
    # None: the worker sent no printf echo, which is not an empty one
    t["stdout"] = logs_to_stdout(result)
    # at the dispatch only: an op layer folding again would double every number
    fold_remote(t["execution"], mcp_span)
    t["symbol"] = built.symbol
    t["shmem"] = int(ask.smem)
    # a salvaged hang cannot confirm its L2 start
    t.update(mcp_exec.l2_start_record(l2_wire, echoed=hang is None))
    if built.warm_cubin is not None and t.get("l2_start") == "warm":
        t["l2_warm"] = {"by": "uninstrumented", "function": built.symbol,
                        "cubin_sha256": hashlib.sha256(built.warm_cubin).hexdigest()}
    if seeded.ps_req is not None:
        record_measured_tables(seeded, result, hang, t)
    if hang is None and ask.verify_execution is not None:
        record_measured_maps(seeded, result)
    t["seeds"] = seeded.seed_shas
    if binding.general:
        t["input_model"] = input_model(seeded, ask.smem)
    if binding.input_effective:
        t["input"] = binding.input_effective
    if ask.target_rel is not None:
        t["source_file"] = ask.target_rel
    if ask.device_iter_cap is not None:
        t["device_cap"] = _device_cap_record(ask.device_iter_cap, probe.raw, built.cap_table)
    return t


def _device_cap_record(k: int, raw: bytes, table: Optional[Tuple[int, int]] = None) -> dict:
    """First-K's record. Header word 1 counts the firings it dropped, out-of-range groups
    included, so a capped capture is never silently read as uncapped. ``table``: the counter
    table's (warps, points) as built, else lis_probe.cuh's defaults."""
    suppressed = (struct.unpack_from("<I", raw, 4)[0] if len(raw) >= 8 else 0)
    warps, subs = table or (64, 256)
    cap = {"k": int(k), "max_warps": warps, "max_subs": subs,
           "suppressed": suppressed, "truncated": suppressed > 0}
    if suppressed >= _COUNT_SAT:
        cap["saturated"] = True
    return cap
