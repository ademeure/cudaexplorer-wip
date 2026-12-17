"""Compile tools: ``precompile_kernels`` warms the cubin cache on CPU workers,
``disassemble_kernel`` compiles and disassembles one kernel with PTX/SASS hints."""
import asyncio
import re
import threading
import time
import uuid
from typing import Annotated

from pydantic import Field

from kernelbox.mcp import auth
from kernelbox.mcp import shape
from kernelbox.mcp import slot
from kernelbox.mcp import validate
from kernelbox.mcp.tools import artifacts as artifact_tools
from kernelbox.mcp.tools import run as run_tools
from kernelbox.mcp.tools.registry import call_started, tool

_MATH = Field(description='"ieee" turns fast math off; absent or "fast": --use_fast_math '
                          "(the default). The reply's math names it.")


def _math_flags(math) -> list:
    """The call's effective NVRTC math switches (absent: fast math)."""
    from kernelbox.nvrtc import check_wire_math, resolve_math
    return resolve_math(check_wire_math(math))


def _viewer_url(st, source_sha16: object) -> str | None:
    """A KernelScope viewer deep link (the hash its webui's kernelFromHash
    reads), only when KBOX_MCP_VIEWER_BASE_URL is set: no field beats a stale URL."""
    base = (st.settings.viewer_base_url or "").strip()
    if not base or not isinstance(source_sha16, str) or not source_sha16:
        return None
    from urllib.parse import quote
    return f"{base}#kernel={quote(source_sha16, safe='')}"


@tool(name="precompile_kernels", structured_output=True)
async def precompile_kernels_tool(st,
                                  sources: Annotated[list, Field(
                                      description="Sources: strings or {source, "
                                                  "defines?, labels?, func_name?}; at "
                                                  "most 512, each at most 100 KiB.")],
                                  gpu_type: Annotated[str | None, Field(
                                      description="Compile for this GPU's arch (Modal: "
                                                  "an admin label; local: only the "
                                                  "served GPU).")] = None,
                                  max_containers: Annotated[int, Field(
                                      description="CPU containers to fan out to, "
                                                  "1..64 (values outside are "
                                                  "clamped).")] = 32,
                                  force: Annotated[bool, Field(
                                      description="Recompile even when the cache holds "
                                                  "the cubin.")] = False,
                                  chunk_size: Annotated[int, Field(
                                      description="Sources per container, 1..32 "
                                                  "(values outside are clamped).")] = 8,
                                  store_async: Annotated[bool, Field(
                                      description="Write the cubin cache "
                                                  "asynchronously.")] = True,
                                  dynamic_batch: Annotated[bool, Field(
                                      description="Let the server regroup sources "
                                                  "across containers.")] = True,
                                  return_cubins: Annotated[bool, Field(
                                      description="Return the cubins (base64).")] = False,
                                  return_ptx: Annotated[bool, Field(
                                      description="Return the PTX.")] = False,
                                  return_sass: Annotated[bool, Field(
                                      description="Return the SASS (nvdisasm).")] = False,
                                  return_source_map: Annotated[bool, Field(
                                      description="Return the SASS source map (needs "
                                                  "return_sass).")] = False,
                                  read_cache: Annotated[bool, Field(
                                      description="Answer from the cubin cache when it "
                                                  "holds the source.")] = False,
                                  cpu: Annotated[float | None, Field(
                                      description="CPUs per container, 0.125..4 "
                                                  "(clamped; default: the server's "
                                                  "setting, 0.5 unless changed).")] = None,
                                  memory_mb: Annotated[int | None, Field(
                                      description="MiB per container, 256..8192 "
                                                  "(clamped; default: the server's "
                                                  "setting, 1024 unless changed).")] = None,
                                  timeout_s: Annotated[float | None, Field(
                                      description="Timeout per compile worker call "
                                                  "in seconds (default: the server's "
                                                  "task timeout, 120 s unless "
                                                  "changed).")] = None,
                                  store_artifact: Annotated[bool, Field(
                                      description="Store the summary as an artifact "
                                                  "(default true).")] = True,
                                  math: Annotated[str | None, _MATH] = None
                                  ) -> dict[str, object]:
    """Admin: warm the shared cubin cache by NVRTC-compiling arbitrary sources
    on Modal CPU workers. Optional return_cubins/ptx/sass. Needs the Modal
    backend: a local-GPU server refuses it. See
    kbox_help('precompile_kernels').

    Compile up to 512 CUDA sources with NVRTC on Modal CPU workers and store
    the cubins in the shared cubin cache, so a later run of the same source
    skips the compile. Use it to pre-warm a sweep whose sources you know up
    front. A local-GPU server has no CPU compile tier and refuses the call:
    there, use disassemble_kernel for PTX/SASS, or run_cubin(kernel_source=...)
    to compile and run.

    Optional outputs: return_cubins (base64), return_ptx (text), return_sass
    (post-ptxas, via nvdisasm) and return_source_map (needs return_sass).

    Out-of-range numbers are clamped, not refused: max_containers 1..64,
    chunk_size 1..32, cpu 0.125..4, memory_mb 256..8192. timeout_s is the
    timeout per compile worker call, not a deadline for the whole fan-out.
    Above the server's task timeout it needs admin, which this tool already
    requires; above the larger of the submission timeout and the task
    timeout it is refused.

    Every source compiles with fast math (--use_fast_math) unless math="ieee";
    the reply's and each item's math names it.

    Reply: the workers' summary plus mode, math, handler_duration_s and
    artifact (a reference to the stored summary; null with
    store_artifact=false).
    """
    auth._require_admin()
    _require_cpu_precompile("precompile_kernels")
    tool_t0 = time.monotonic()
    math_flags = _math_flags(math)
    gpu_type = validate._coerce_admin_gpu_type(gpu_type)
    normalized = validate._normalize_precompile_sources(sources)
    try:
        max_containers = int(max_containers)
        chunk_size = int(chunk_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"max_containers and chunk_size must be integers; got "
            f"max_containers={max_containers!r}, chunk_size={chunk_size!r} "
            "(max_containers is clamped to 1..64, chunk_size to 1..32)") from exc
    max_containers = max(1, min(64, max_containers))
    chunk_size = max(1, min(32, chunk_size))
    if cpu is None:
        cpu = st.settings.cpu_precompile_cpu
    try:
        cpu = float(cpu)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"cpu must be a number of CPUs per container, 0.125..4; got "
            f"{cpu!r}") from exc
    cpu = max(0.125, min(4.0, cpu))
    if memory_mb is None:
        memory_mb = st.settings.cpu_precompile_memory_mb
    try:
        memory_mb = int(memory_mb)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"memory_mb must be an integer number of MiB per container, "
            f"256..8192; got {memory_mb!r}") from exc
    memory_mb = max(256, min(8192, memory_mb))
    timeout = validate._coerce_gpu_task_timeout_override(
        st, timeout_s, label="timeout_s")
    from kernelbox.backends import get_gpu
    gpu = get_gpu()
    result = await run_tools._gpu_eval_callable(
        gpu, "precompile_kernel_sources")(  # type: ignore[misc]
            normalized,
            gpu_type=gpu_type,
            max_containers=max_containers,
            force=bool(force),
            chunk_size=chunk_size,
            store_async=bool(store_async),
            dynamic_batch=bool(dynamic_batch),
            return_cubins=bool(return_cubins),
            return_ptx=bool(return_ptx),
            return_sass=bool(return_sass),
            return_source_map=bool(return_source_map) and bool(return_sass),
            read_cache=bool(read_cache),
            cpu=cpu,
            memory=memory_mb,
            timeout=int(timeout),
            math_flags=math_flags,
        )
    result["mode"] = "precompile_kernels"
    from rsi_core.mathmode import math_mode
    from kernelbox.nvrtc import WIRE_OPT_OUT
    result["math"] = math_mode(math_flags, opt_out=WIRE_OPT_OUT)
    result["handler_duration_s"] = round(time.monotonic() - tool_t0, 3)
    artifact = None
    if store_artifact:
        artifact = await asyncio.to_thread(lambda: artifact_tools._write_artifact_json(st,
            owner=auth.agent_id_var.get(),
            kind="precompile_kernels",
            label=f"{gpu_type or 'default'}:{uuid.uuid4().hex[:8]}",
            payload={
                "summary": result,
                "sources": [
                    {
                        "digest": shape._kernel_sources_digest([item["source"]]),
                        "defines": item.get("defines"),
                        "labels": item.get("labels"),
                        "func_name": item.get("func_name"),
                    }
                    for item in normalized
                ],
            },
        ))
    result["artifact"] = artifact
    return result


_PTX_STAT_PATTERNS = (
    ("maxnreg", re.compile(r"\.maxnreg\s+(\d+)")),
    ("registers", re.compile(r"// Used\s+(\d+)\s+registers")),
    ("spill_stores", re.compile(r"//\s+(\d+)\s+stack frame")),
)


# Any dotted variant counts; the lookbehind keeps ``ncp.async`` from matching.
_PTX_MARKER_PATTERNS = (
    ("uses_mma", re.compile(r"(?<![A-Za-z_])mma\.[\w\.]+")),
    ("uses_wmma", re.compile(r"(?<![A-Za-z_])wmma\.[\w\.]+")),
    ("uses_wgmma", re.compile(r"(?<![A-Za-z_])wgmma\b")),
    ("uses_ldmatrix", re.compile(r"(?<![A-Za-z_])ldmatrix\b")),
    ("uses_cp_async", re.compile(r"(?<![A-Za-z_])cp\.async\b")),
    ("uses_tcgen05", re.compile(r"(?<![A-Za-z_])tcgen05\b")),
)


_SASS_MARKER_PATTERNS = (
    ("uses_hmma", re.compile(r"\bHMMA\b")),     # FP16/BF16 tensor core
    ("uses_imma", re.compile(r"\bIMMA\b")),     # INT8 tensor core
    ("uses_qmma", re.compile(r"\bQMMA\b")),     # FP8 tensor core (Hopper)
    ("uses_dmma", re.compile(r"\bDMMA\b")),     # FP64 tensor core (Hopper)
    ("uses_bmma", re.compile(r"\bBMMA\b")),     # 1-bit tensor core
    ("uses_wgmma", re.compile(r"\bWGMMA\b")),   # warp-group async TC
    ("uses_ldsm", re.compile(r"\bLDSM\b")),     # ldmatrix shared->reg
    ("uses_ldgsts", re.compile(r"\bLDGSTS\b")),  # cp.async global->shared
    ("uses_tcgen05", re.compile(r"\bTCGEN05\b")),  # Blackwell TC
    ("uses_bar_sync", re.compile(r"\bBAR\.SYNC\b")),
    ("uses_local_mem", re.compile(r"\b(?:LDL|STL)\b")),
)


# A SASS instruction line, with or without nvdisasm's /*offset*/ prefix. At
# least three capitals, so registers (R0) and address fragments never count.
_SASS_INSTRUCTION_LINE = re.compile(
    r"(?:^|\s|\*/)\s*[A-Z][A-Z0-9_]{2,}(?:\.[A-Z0-9_]+)*\s")


def _disasm_marker_hints(text: str, surface: str, patterns: tuple) -> dict:
    markers, counts = {}, {}
    for key, pattern in patterns:
        n = len(pattern.findall(text))
        if n:
            markers[key] = True
            counts[key[5:] if key.startswith("uses_") else key] = n
    return {f"{surface}_markers": markers,
            f"{surface}_marker_counts": counts} if markers else {}


def _disasm_hints(entry: dict) -> dict:
    hints = {}
    for surface, extract in (("ptx", _disasm_extract_ptx_hints),
                             ("sass", _disasm_extract_sass_hints)):
        text = entry.get(f"{surface}_text")
        if isinstance(text, str):
            hints.update(extract(text))
    return hints


def _disasm_extract_ptx_hints(ptx_text: str) -> dict:
    hints: dict = {}
    for key, pattern in _PTX_STAT_PATTERNS:
        m = pattern.search(ptx_text)
        if m:
            try:
                hints[key] = int(m.group(1))
            except (ValueError, IndexError):
                pass
    hints.update(_disasm_marker_hints(ptx_text, "ptx", _PTX_MARKER_PATTERNS))
    return hints


def _disasm_extract_sass_hints(sass_text: str) -> dict:
    # Post-ptxas, so authoritative; PTX shows only NVRTC's intent.
    hints = _disasm_marker_hints(sass_text, "sass", _SASS_MARKER_PATTERNS)
    inst_count = sum(
        1 for ln in sass_text.splitlines()
        if _SASS_INSTRUCTION_LINE.search(ln))
    if inst_count > 0:
        hints["sass_instruction_count"] = inst_count
    return hints


def _disasm_marker_delta(a_hints: dict, b_hints: dict) -> dict:
    """Per-marker ``{a, b, delta}`` counts (delta = b - a: candidate less
    baseline), plus the SASS instruction count's."""
    out: dict = {}
    for surface in ("ptx", "sass"):
        a_counts = a_hints.get(f"{surface}_marker_counts") or {}
        b_counts = b_hints.get(f"{surface}_marker_counts") or {}
        keys = set(a_counts) | set(b_counts)
        if not keys:
            continue
        deltas: dict = {}
        for k in sorted(keys):
            a = int(a_counts.get(k, 0))
            b = int(b_counts.get(k, 0))
            if a == 0 and b == 0:
                continue
            deltas[k] = {"a": a, "b": b, "delta": b - a}
        if deltas:
            out[f"{surface}_marker_counts_delta"] = deltas
    a_inst = a_hints.get("sass_instruction_count")
    b_inst = b_hints.get("sass_instruction_count")
    if isinstance(a_inst, int) and isinstance(b_inst, int):
        out["sass_instruction_count_delta"] = {
            "a": a_inst, "b": b_inst, "delta": b_inst - a_inst}
    return out


@tool(name="disassemble_kernel", structured_output=True, probe_wait_arg="timeout_s")
async def disassemble_kernel_tool(st,
                                  kernel_source: Annotated[str, Field(
                                      description="One CUDA source, at most 100 KiB.")],
                                  defines: Annotated[object | None, Field(
                                      description="NVRTC -D macros {NAME: value}; "
                                                  "applied to baseline_source "
                                                  "too.")] = None,
                                  func_name: Annotated[str | None, Field(
                                      description="The __global__ entry name, when the "
                                                  "source has several.")] = None,
                                  target_arch: Annotated[str | None, Field(
                                      description="Compile for this arch, e.g. "
                                                  "'sm_103a' (default: the server's "
                                                  "GPU).")] = None,
                                  gpu_type: Annotated[str | None, Field(
                                      description="Compile for this GPU's arch (Modal: "
                                                  "an admin label; local: only the "
                                                  "served GPU).")] = None,
                                  include_ptx: Annotated[bool, Field(
                                      description="Return the PTX (default true).")] = True,
                                  include_sass: Annotated[bool, Field(
                                      description="Run nvdisasm and return the SASS "
                                                  "(default true).")] = True,
                                  source_map: Annotated[bool, Field(
                                      description="Annotate the SASS with source lines "
                                                  "(needs include_sass).")] = False,
                                  timeout_s: Annotated[float | None, Field(
                                      description="Compile timeout in seconds "
                                                  "(default: the server's task "
                                                  "timeout, 120 s unless changed; "
                                                  "above that: admin only).")] = None,
                                  baseline_source: Annotated[str | None, Field(
                                      description="A second source to compile; the "
                                                  "reply adds a marker-count delta "
                                                  "against it.")] = None,
                                  math: Annotated[str | None, _MATH] = None,
                                  ) -> dict[str, object]:
    """Compile a CUDA kernel via NVRTC + return PTX (NVRTC IR) and SASS
    (post-ptxas via nvdisasm). Verify codegen —
    mma.sync/wgmma/ldmatrix/cp.async/tcgen05/local-mem spills. Pass
    include_sass=False to skip nvdisasm when PTX is enough. Pass
    ``baseline_source`` to compile two kernels and emit a structured
    marker-count delta — proves e.g. "this refactor dropped one BAR.SYNC".
    ``hints`` always carries per-marker COUNTS plus the boolean
    ``*_markers`` flags. No GPU run. Admin only on the Modal backend; any
    tier on a local-GPU server, unless it is a network one whose include
    jail is off (capabilities.disassemble_kernel). See kbox_help('disassemble_kernel') for the
    full result schema and kbox_help('disasm') for the shared marker taxonomy.

    disassemble_kernel(kernel_source, ...) — one-shot NVRTC compile that
    returns PTX/SASS. No GPU dispatch, no tracker. Who may call it depends
    on the backend; see "Where it runs" at the end.

    Args:
      kernel_source     str        single CUDA source (at most 100 KiB)
      baseline_source   str|None   opt-in: a SECOND source to compile
                                    in the same call. The candidate's
                                    hints/markers are diffed against
                                    the baseline's and a structured
                                    marker-count delta is emitted at
                                    ``markers_delta``. Use this to
                                    prove statements like "my refactor
                                    dropped one BAR.SYNC" without
                                    grepping two SASS dumps by hand.
      defines           dict|None  -DNAME=VAL pairs (applied to both)
      func_name         str|None   explicit __global__ entry name
      target_arch       str|None   e.g. 'sm_90a' (default = server GPU)
      gpu_type          str|None   compile for this GPU's arch (Modal: an
                                    admin label; local: only the served
                                    GPU)
      include_ptx       bool       keep PTX text (default True)
      include_sass      bool       run nvdisasm (default True; pass
                                    False to save a subprocess when PTX
                                    alone is enough)
      source_map        bool       opt-in SASS↔source line annotation;
                                    requires include_sass=True. Adds
                                    sass_source_map +
                                    sass_source_annotated to the
                                    response. See kbox_help('disasm').
      timeout_s         float|None  compile timeout in s (default: the
                                    server's task timeout, 120 s unless
                                    changed; above it: admin only)
      math              str|None   "ieee" turns fast math off; absent or
                                    "fast": --use_fast_math (the default).
                                    Applies to baseline_source too.

    Response: {ok, sm_arch, ptx_text, ptx_bytes, ptx_truncated,
    sass_text, sass_bytes, sass_truncated, sass_disasm_s,
    source_sha16, hints: {maxnreg?, registers?, spill_stores?,
    ptx_markers, ptx_marker_counts, sass_markers, sass_marker_counts,
    sass_instruction_count}, error?, sass_error?, sass_returncode?,
    sass_source_map?, sass_source_annotated?,
    sass_source_map_truncated?, sass_source_map_overflow?,
    sass_source_map_unavailable?, sass_source_text_unavailable?,
    sass_source_map_error?,
    baseline?, markers_delta?, viewer_url?, math?: {mode, flags,
    opt_out?}}.

    ``viewer_url`` is OPTIONAL: a ``<base>#kernel=<source_sha16>``
    deep-link into the separate kernelscope SASS/register viewer,
    present only when the operator sets ``KBOX_MCP_VIEWER_BASE_URL``
    (an operator setting); omitted entirely otherwise.

    When ``baseline_source`` is provided, the response also carries:
      baseline:        {ok, source_sha16?, hints?, error?, viewer_url?}
      markers_delta:   {ptx_marker_counts_delta?, 
                        sass_marker_counts_delta?,
                        sass_instruction_count_delta?}
        each delta is shaped {<name>: {a, b, delta}} where
          a = baseline count, b = candidate count, delta = b - a.
        Negative delta on bar_sync / local_mem = the candidate
        eliminated barriers / spilled less. Positive on hmma /
        wgmma = the candidate uses tensor cores where the baseline
        didn't.

    Marker taxonomy: see kbox_help('disasm').

    Caps: PTX 256 KiB, SASS 1 MiB per kernel — larger outputs are
    truncated with a marker line.

    Where it runs: on the Modal backend, a CPU compile container (admin:
    it spends one per call). On a local-GPU server, this host itself, at
    any tier: that server already compiles run_cubin sources in-process,
    and this adds nvdisasm (the sass-isa wrapper: slot gate, memory cap)
    under a rate-limit charge and one compile at a time. With its include
    jail off (KBOX_NVRTC_INCLUDE_JAIL=off), a network server there takes no
    source from any caller, as it takes no run_cubin kernel_source
    (validate.unjailed_source_refusal). gpu_type there
    may only name the served GPU; target_arch picks another arch.
    """
    local = _backend_local_compile()
    if not local:
        # The Modal CPU tier spends a container per call.
        auth._require_admin()
        _require_cpu_precompile("disassemble_kernel")
    # the call's start, from before app._bind's wait for the GPU's driver, which a call that names
    # a gpu_type makes: its duration and its timeout_s count that wait too
    t0 = call_started()
    math_flags = _math_flags(math)
    if not isinstance(kernel_source, str) or not kernel_source.strip():
        raise ValueError(
            "kernel_source must be a non-empty string: pass the CUDA C++ "
            "source text that defines the __global__ kernel")
    if len(kernel_source) > validate._MAX_CODE_BYTES:
        raise ValueError(
            f"kernel_source is too large: {len(kernel_source)} characters "
            f"(max {validate._MAX_CODE_BYTES}, 100 KiB); trim the source, "
            "for example drop code the kernel does not use")
    if baseline_source is not None:
        if not isinstance(baseline_source, str) or not baseline_source.strip():
            raise ValueError(
                "baseline_source must be a non-empty string when given; omit "
                "it to disassemble kernel_source alone")
        if len(baseline_source) > validate._MAX_CODE_BYTES:
            raise ValueError(
                f"baseline_source is too large: {len(baseline_source)} "
                f"characters (max {validate._MAX_CODE_BYTES}, 100 KiB); trim "
                "the source, for example drop code the kernel does not use")
    gpu_type = (validate._coerce_open_gpu_type(gpu_type) if local
                else validate._coerce_admin_gpu_type(gpu_type))
    sources: list[dict] = [{"source": kernel_source}]
    if baseline_source is not None:
        sources.append({"source": baseline_source})
    for item in sources:
        if defines is not None:
            item["defines"] = defines
        if isinstance(func_name, str) and func_name:
            item["func_name"] = func_name
    normalized = validate._normalize_precompile_sources(sources)
    timeout = validate._coerce_gpu_task_timeout_override(
        st, timeout_s, label="timeout_s")
    if local:
        result = await _disassemble_on_this_host(
            st, normalized, defines=defines, target_arch=target_arch,
            include_ptx=bool(include_ptx), include_sass=bool(include_sass),
            source_map=bool(source_map) and bool(include_sass),
            timeout=timeout, started=t0, math_flags=math_flags)
    else:
        from kernelbox.backends import get_gpu
        gpu = get_gpu()
        result = await run_tools._gpu_eval_callable(
            gpu, "precompile_kernel_sources")(  # type: ignore[misc]
                normalized,
                gpu_type=gpu_type,
                max_containers=1,
                force=False,
                chunk_size=max(len(sources), 1),
                store_async=False,
                dynamic_batch=False,
                return_cubins=False,
                return_ptx=bool(include_ptx),
                return_sass=bool(include_sass),
                return_source_map=bool(source_map) and bool(include_sass),
                read_cache=False,
                cpu=0.5,
                memory=1024,
                timeout=int(timeout),
                math_flags=math_flags,
            )
    items = result.get("items") or result.get("results") or []
    first = items[0] if items else {}
    # The backend may nest its batch envelope as results[N].items[M].
    nested_items = []
    if isinstance(first, dict) and isinstance(first.get("items"), list):
        nested_items = first.get("items") or []
        first = nested_items[0] if nested_items else first
    # The outer slot first, then the nested layout; neither says baseline_unavailable.
    baseline_first: dict | None = None
    if baseline_source is not None:
        if len(items) > 1 and isinstance(items[1], dict):
            cand = items[1]
            if isinstance(cand.get("items"), list) and cand["items"]:
                baseline_first = cand["items"][0]
            else:
                baseline_first = cand
        elif len(nested_items) > 1 and isinstance(nested_items[1], dict):
            baseline_first = nested_items[1]
    # Only non-null fields, so ``"ptx_text" in resp`` says whether PTX came back.
    out: dict = {
        "ok": bool(first.get("ok")),
        "duration_s": round(time.monotonic() - t0, 3),
    }
    sm_arch = first.get("sm_arch") or result.get("sm_arch")
    if sm_arch is not None:
        out["sm_arch"] = sm_arch
    for key in ("source_sha16", "ptx_text", "ptx_bytes",
                "sass_text", "sass_bytes", "sass_disasm_s",
                "sass_source_map", "sass_source_annotated",
                "sass_source_map_unavailable",
                "sass_source_text_unavailable",
                "sass_source_map_error",
                "sass_source_map_overflow", "math"):
        v = first.get(key)
        if v is not None:
            out[key] = v
    vu = _viewer_url(st, out.get("source_sha16"))
    if vu is not None:
        out["viewer_url"] = vu
    for flag_key in ("ptx_truncated", "sass_truncated",
                     "sass_source_map_truncated",
                     "sass_source_annotated_truncated"):
        if first.get(flag_key):
            out[flag_key] = True
    if first.get("sass_error"):
        out["sass_error"] = first["sass_error"]
    if first.get("sass_returncode") is not None:
        out["sass_returncode"] = first["sass_returncode"]
    if "error" in first:
        out["error"] = first["error"]
        if first.get("error_type") is not None:
            out["error_type"] = first["error_type"]
    hints = _disasm_hints(first)
    if hints:
        out["hints"] = hints
    # A failed baseline never masks the candidate's result.
    if baseline_source is not None and baseline_first is None:
        out["baseline_unavailable"] = True
    if baseline_first is not None:
        baseline_ok = bool(baseline_first.get("ok"))
        baseline_out: dict = {"ok": baseline_ok}
        if baseline_first.get("source_sha16"):
            baseline_out["source_sha16"] = baseline_first["source_sha16"]
            vu_base = _viewer_url(st, baseline_first["source_sha16"])
            if vu_base is not None:
                baseline_out["viewer_url"] = vu_base
        if baseline_first.get("error"):
            baseline_out["error"] = baseline_first["error"]
        b_hints = _disasm_hints(baseline_first)
        if b_hints:
            baseline_out["hints"] = b_hints
        out["baseline"] = baseline_out
        if baseline_ok and (hints or b_hints):
            delta = _disasm_marker_delta(b_hints, hints)
            if delta:
                out["markers_delta"] = delta
    return out


async def _disassemble_on_this_host(st, normalized: list, *, defines,
                                    target_arch, include_ptx: bool,
                                    include_sass: bool, source_map: bool,
                                    timeout: float, started: float, math_flags=None) -> dict:
    """NVRTC + nvdisasm on this host, one compile at a time server-wide, within ``timeout`` (s)
    of the call's start, ``started``; -> the Modal CPU tier's ``{items: [...]}`` shape."""
    from kernelbox import _compiled_view
    from kernelbox import served_catalog as _served_catalog
    from kernelbox.mcp import limits
    why = validate.unjailed_source_refusal(st, "disassemble_kernel")
    if why:                                     # before the rate limit: a refusal costs nothing
        raise ValueError(why)
    limits._check_rate_limit(st)
    norm_defines = validate._normalize_defines(defines, kernel_count=1,
                                               label="defines")
    if isinstance(norm_defines, list):          # the one-kernel list form
        norm_defines = norm_defines[0]

    # A person's compile is held to the call ceiling and stopped at it, never in NVRTC in this
    # process, which nothing can stop: a person must not hold the box's one compile slot and its
    # CPUs for the jail's 900 s, call after call.
    from kerneltools import include_jail
    person = auth._is_person()
    ceiling = st.settings.person_gpu_call_max_s
    if person and not include_jail.jail_required():
        raise ValueError(
            "disassemble_kernel is off for a person on this KernelBox: a person's source "
            "compiles only in the include jail, which can be stopped at the "
            f"{ceiling:g} s limit, and the operator turned the jail off "
            f"({include_jail.JAIL_ENV}=off). Disassemble a built cubin instead "
            "with sass_analyze(cubin_b64=...).")
    held = person and timeout > ceiling
    if held:
        timeout = ceiling
    # A caller that is gone must not leave a compile behind: the lock wait and
    # each compile check first. One already started runs on: NVRTC cannot be stopped,
    # except a person's, whose jailed child is killed (include_jail.STOP).
    deadline = started + timeout
    abandoned = threading.Event()

    # The GPU's arch for a call that names none, read here, before the one compile slot: the wait
    # for the GPU's driver probe holds no thread, as every other caller's wait does, and lasts at
    # most the call's timeout, after which the call says the driver kept it waiting. A read that
    # fails answers at once, so no one else's compile ever waits behind the driver.
    arch = target_arch
    if not arch:
        try:
            if not _compiled_view.target_arch_override():
                await _served_catalog.probe_device_off_loop(most=deadline - time.monotonic())
            arch = _compiled_view.default_target_arch()     # the probe's answer, cached
        except Exception as exc:                          # noqa: BLE001 - each item says why
            limit = None
            if isinstance(exc, _served_catalog.DriverWaitLimited):    # the call's limit ran out first
                limit = (f"the {ceiling:g} s this KernelBox lets a person's call take "
                         "(KBOX_MCP_PERSON_GPU_CALL_MAX_S)" if held else "this call's timeout_s")
            return {"items": [_compiled_view.no_target_arch_item(
                s["source"], exc, limit=limit, larger_helps=limit is not None and not held)
                for s in normalized]}
    # The time the call spent before its compile can start, waiting for the GPU's driver here or,
    # for a call that names a gpu_type, in app._bind: a call that then times out names it, since
    # its compile had only the rest of the timeout.
    driver_s = time.monotonic() - started

    def _gone() -> bool:
        return abandoned.is_set() or time.monotonic() >= deadline

    # The call waits for the one compile slot on the event loop (slot.Slot), below, and takes one
    # of the loop's worker threads only to compile: a call that waited for the slot on a worker
    # held that worker from every run's GPU call. _run takes the slot without waiting, and
    # answers TAKEN when another call took it first.
    compile_slot = st.local_compile_slot

    def _run() -> "dict | object | None":
        if _gone():
            return None
        if not compile_slot.take():
            return slot.TAKEN
        stop = include_jail.STOP.set(abandoned) if person else None
        try:
            items = []
            for s in normalized:
                if _gone():
                    return None
                items.append(_compiled_view.disassemble_source(
                    s["source"], defines=norm_defines,
                    func_name=s.get("func_name"), target_arch=arch,
                    include_ptx=include_ptx, include_sass=include_sass,
                    source_map=source_map, math_flags=math_flags))
            return {"items": items}
        finally:
            if stop is not None:
                include_jail.STOP.reset(stop)
            compile_slot.give_back()
    waited = (f", {driver_s:.1f} s of which went to waiting for this GPU's driver"
              if driver_s >= 0.5 else "")
    why = (f"disassemble_kernel did not finish in {timeout:g} s on this host{waited} "
           "(one compile runs at a time, and one that started keeps its slot "
           "until NVRTC returns); pass a larger timeout_s or a smaller source")
    if held:
        why = (f"disassemble_kernel did not finish in the {ceiling:g} s this KernelBox lets a "
               f"person's compile take (KBOX_MCP_PERSON_GPU_CALL_MAX_S){waited}, so it was "
               "stopped; send a smaller source")
    try:
        # a person is a person-tier token's sub-client, one of the many people it serves
        out = await asyncio.wait_for(
            compile_slot.run(_run, gone=_gone, person=auth._client_key() if person else None),
            max(0.0, deadline - time.monotonic()))
    except asyncio.TimeoutError:
        abandoned.set()
        raise TimeoutError(why) from None
    except asyncio.CancelledError:
        abandoned.set()
        raise
    if out is None:                  # the slot stayed busy past the deadline
        raise TimeoutError(why)
    return out


def _backend_local_compile() -> bool:
    """On the local backend this host compiles run_cubin sources already, so
    disassemble_kernel compiles here too."""
    from kernelbox.backends import LocalGPU, get_gpu
    try:
        return isinstance(get_gpu(), LocalGPU)
    except Exception:                                     # noqa: BLE001
        return False


def _backend_cpu_precompile() -> bool:
    """Whether the backend overrides precompile_kernel_sources (only ModalGPU does)."""
    from kernelbox.backends import GPUBackend, get_gpu
    try:
        impl = getattr(get_gpu(), "precompile_kernel_sources", None)
    except Exception:                                     # noqa: BLE001
        return False
    return (callable(impl) and getattr(impl, "__func__", None)
            is not GPUBackend.precompile_kernel_sources)


def _require_cpu_precompile(tool_name: str) -> None:
    if not _backend_cpu_precompile():
        raise RuntimeError(
            f"{tool_name} needs a CPU compile tier, and this server's GPU "
            "backend has none (only the Modal backend does). For SASS of a "
            "built cubin use sass_analyze(cubin_b64=...); to compile and run "
            "a source use run_cubin(kernel_source=...).")
