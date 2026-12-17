"""The agent-visible compiled block: cubin payloads, SASS and resources. Capped cubins carry a
head and identity, never a reusable payload. nvdisasm runs through the one door, rsi_core.nvdisasm
(root CLAUDE.md rule 4)."""
from __future__ import annotations

import base64
from contextlib import nullcontext
import hashlib
import os
import re
import subprocess
import tempfile
import zlib

from rsi_core import distribution, nvdisasm as _nvd, serve_mode
from rsi_core.nvinfo_notes import without_note_labels
from rsi_core import toolkit as _toolkit
from ._container_usage import in_modal_container

RETURN_COMPILED_KEYS = ("cubin", "sass", "resources")
# Cubin payload cap shared across rows; capped output is not reusable.
CUBIN_RETURN_BUDGET_CHARS = 1 << 20
_CUBIN_HEAD_BYTES = 256
SASS_FORMATS = ("spans", "plain")
# Per-cubin SASS cap, as disassemble_kernel keeps.
SASS_MAX_BYTES = 1 << 20
_NVDISASM_TIMEOUT_S = 60.0
_NVDISASM_MAX_OUTPUT = 64 << 20
_CUOBJDUMP_TIMEOUT_S = 30.0
_INSTR_BYTES = 16

_OFFSET_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/")
_SECTION_RE = re.compile(r"\.section\s+\.text\.([^\s,\"]+)")
_LABEL_RE = re.compile(r"^\s*(\.L\w+):\s*$")
_FUNCTION_RE = re.compile(r"^\s*Function\s+([^\s:]+)\s*:")
_RESOURCE_RE = re.compile(r"([A-Z]+(?:\[\d+\])?):(\d+)")
# cuobjdump's resource names -> this block's keys (bytes unless noted).
_RESOURCE_KEYS = {"REG": "registers", "STACK": "stack_bytes",
                  "SHARED": "shared_bytes", "LOCAL": "local_bytes",
                  "TEXTURE": "textures", "SURFACE": "surfaces",
                  "SAMPLER": "samplers"}

SPANS_LEGEND = (
    "# Control spans: {S<stall 0-15> [Y = may yield] W<write SB 0-5|-> "
    "R<read SB 0-5|-> B<wait SBs 0-5,..|->}; text is nvdisasm -c (read-only "
    "view: kbox sass text-edit makes an editable one).")


def normalize_return_compiled(raw, *, label: str = "return_compiled"
                              ) -> "dict | None":
    """``return_compiled`` -> ``{"cubin", "sass": "spans"|"plain"|None, "resources"}`` or None;
    unknown keys refuse (a misspelt ``sas`` must not come back empty)."""
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError(
            f"{label} must be an object {{cubin?: bool, sass?: "
            f"{'|'.join(repr(s) for s in SASS_FORMATS)}|false, "
            "resources?: bool}")
    unknown = sorted(set(raw) - set(RETURN_COMPILED_KEYS))
    if unknown:
        raise ValueError(f"{label}: unknown keys {unknown}; the keys are "
                         f"{list(RETURN_COMPILED_KEYS)}")
    out: dict = {}
    for key in ("cubin", "resources"):
        value = raw.get(key, False)
        if not isinstance(value, bool):
            raise ValueError(f"{label}.{key} must be true or false")
        out[key] = value
    sass = raw.get("sass", False)
    if sass is None or sass is False:
        out["sass"] = None
    elif sass in SASS_FORMATS:
        out["sass"] = sass
    else:
        raise ValueError(f"{label}.sass must be one of {list(SASS_FORMATS)} "
                         f"or false, got {sass!r}")
    if not (out["cubin"] or out["sass"] or out["resources"]):
        return None
    return out


def _tool_path(name: str, env: str) -> "str | None":
    """The ambient lookup (_ambient_tool_path); under a toolkit epoch the root's alone, ``$ENV`` held
    to it (rsi_core.toolkit.resolve)."""
    return _toolkit.resolve(name, lambda: _ambient_tool_path(name, env), override=env)


def _ambient_tool_path(name: str, env: str) -> "str | None":
    """``$ENV``, else the nvdisasm every call runs (rsi_core.nvdisasm, the 13.4 oracle) or any other tool
    from the compile toolkit (rsi_core.toolkit.cuda_tool), never the oracle's own install, because a
    reader must not be older than the compiler: cuobjdump 13.4's -elf refuses a cubin nvcc 13.5 built
   . The nvdisasm branch serves test_compiled_view's HAVE_NVDISASM; cuda_tool refuses it."""
    cand = os.environ.get(env)
    if cand:
        return cand
    if name in _toolkit.ORACLE_TOOLS:
        try:
            return _nvd.path()
        except _nvd.Unavailable:
            return None
    return _toolkit.cuda_tool(name)


def _stop_event():
    """The event that stops this thread's tools with its call (include_jail.STOP: a person-tier
    call's preempt event), or None."""
    from kerneltools.include_jail import STOP
    return STOP.get()


def _stopped(why: str) -> Exception:
    """A tool stopped with its call: the call's preemption, never one item's error."""
    from ._worker_ipc import WorkerPreemptedError
    return WorkerPreemptedError(f"{why} was stopped with its call")


def _check_stop(what: str) -> None:
    stop = _stop_event()
    if stop is not None and stop.is_set():
        raise _stopped(what)


def nvdisasm_listing(data: bytes, flags=("-c",), *,
                     timeout: float = _NVDISASM_TIMEOUT_S
                     ) -> "tuple[str | None, str | None]":
    """``(listing, None)`` or ``(None, why)`` for the cubin ``data``. The listing has no label
    that only a per-instruction table accounts for (rsi_core.nvinfo_notes). A call's stop event kills
    the running nvdisasm (_nvd.cancelled_by) and raises the call's preemption."""
    stop = _stop_event()
    try:
        if stop is None:
            listing = _nvd.disasm(bytes(data), *flags, timeout=timeout, out_cap=_NVDISASM_MAX_OUTPUT)
        else:
            with _nvd.cancelled_by(stop):
                listing = _nvd.disasm(bytes(data), *flags, timeout=timeout, out_cap=_NVDISASM_MAX_OUTPUT)
        return without_note_labels(listing, bytes(data)), None
    except _nvd.Cancelled:
        raise _stopped("nvdisasm") from None
    except (_nvd.Error, _nvd.Unavailable) as exc:
        detail = getattr(exc, "stderr", "") or exc
        return None, f"nvdisasm failed: {type(exc).__name__}: {str(detail)[-500:]}"


def _tool_listing(data, tool, env, flags, timeout):
    try:
        exe = _tool_path(tool, env)
    except ValueError as exc:       # a toolkit epoch's refusal
        return None, f"{tool} did not run: {exc}"
    if exe is None:
        return None, f"{tool} not found (set {env} or CUDA_HOME)"
    stop = _stop_event()
    with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
        tf.write(bytes(data))
        tf.flush()
        try:
            if stop is None:
                r = subprocess.run([exe, *flags, tf.name], capture_output=True,
                                   text=True, timeout=timeout)
                rc, out, err = r.returncode, r.stdout, r.stderr
            else:
                # a person's call: killed with it
                from kerneltools.include_jail import CompileStopped, run_stoppable
                try:
                    out, err, rc = run_stoppable([exe, *flags, tf.name], None, stop, timeout)
                except CompileStopped:
                    raise _stopped(tool) from None
                out, err = out.decode(errors="replace"), err.decode(errors="replace")
        except subprocess.TimeoutExpired:
            return None, f"{tool} timed out after {timeout:g} s"
        except OSError as exc:
            return None, f"{tool} at {exe} did not run: {exc}"
    if rc != 0:
        return None, f"{tool} exited {rc}: {err[-500:]}"
    return out, None


def resource_usage(data: bytes, *, timeout: float = _CUOBJDUMP_TIMEOUT_S
                   ) -> "tuple[dict | None, str | None]":
    """cuobjdump ``--dump-resource-usage`` as ``({function: {registers, stack_bytes, ...}},
    None)`` or ``(None, why)``; NVIDIA's numbers, never re-derived."""
    listing, error = _tool_listing(
        data, "cuobjdump", "CUOBJDUMP", ("--dump-resource-usage",), timeout)
    if error is not None:
        return None, error
    out: dict = {}
    fn = None
    for line in listing.splitlines():
        m = _FUNCTION_RE.match(line)
        if m:
            fn = m.group(1)
            continue
        if fn is None or "REG:" not in line:
            continue
        row: dict = {}
        for name, value in _RESOURCE_RE.findall(line):
            if name.startswith("CONSTANT["):
                row.setdefault("constant_bytes", {})[name[9:-1]] = int(value)
            elif name in _RESOURCE_KEYS:
                row[_RESOURCE_KEYS[name]] = int(value)
        out[fn] = row
        fn = None
    if not out:
        return None, "cuobjdump printed no per-function resource usage"
    return out, None


def _sections(listing: str) -> "list[tuple[str, list[str]]]":
    out: list = []
    for line in listing.splitlines():
        m = _SECTION_RE.search(line)
        if m:
            out.append((m.group(1), []))
        elif out:
            out[-1][1].append(line)
    return out


def _row_text(line: str) -> str:
    return " ".join(line.split("*/", 1)[-1].split())


def spans_text(data: bytes, listing: str) -> "tuple[str, dict]":
    """The spans view and per-function instruction counts, control words spelled by
    :func:`rsi_core.ctrl.span` so this and ``kbox sass text-edit`` agree."""
    from kerneltools.sassedit import CubinText
    from rsi_core.ctrl import span as render
    ct = CubinText(data)
    lines = [SPANS_LEGEND]
    counts: dict = {}
    for fn, body in _sections(listing):
        try:
            words = [int.from_bytes(enc, "little")
                     for _i, _off, enc in ct.instructions(fn)]
        except ValueError as exc:
            lines.append(f"# function {fn}: no .text section to read control "
                         f"words from ({exc})")
            continue
        rows = []
        for line in body:
            m = _OFFSET_RE.search(line)
            if m:
                pc = int(m.group(1), 16)
                idx = pc // _INSTR_BYTES
                if not 0 <= idx < len(words):
                    rows.append(f"[0x{pc:x}] {{?}} {_row_text(line)}")
                    continue
                rows.append(f"[0x{pc:x}] {render(words[idx])} "
                            f"{_row_text(line)}")
                continue
            lab = _LABEL_RE.match(line)
            if lab:
                rows.append(f"{lab.group(1)}:")
        counts[fn] = sum(1 for r in rows if r.startswith("[0x"))
        lines.append(f"# function {fn}: {counts[fn]} instructions")
        lines.extend(rows)
    return "\n".join(lines) + "\n", counts


def _cubin_arch(data: bytes) -> "str | None":
    """The fleet arch from ELF e_flags (SM90 -> sm_90a, SM80 -> sm_80), or None."""
    from rsi_core.arches import ALL_ARCHS, canonical_arch
    if len(data) < 0x34 or data[:4] != b"\x7fELF" or not data[0x31]:
        return None
    arch = canonical_arch("sm_%d" % data[0x31], alias=True)
    return arch if arch in ALL_ARCHS else None


def _cap(text: str) -> "tuple[str, bool]":
    raw = text.encode()
    if len(raw) <= SASS_MAX_BYTES:
        return text, False
    cut = raw[:SASS_MAX_BYTES].decode(errors="ignore")
    cut = cut[:cut.rfind("\n") + 1] or cut
    return (cut + f"# [kbox: SASS truncated at {SASS_MAX_BYTES} bytes; "
            f"{len(raw)} in all]\n"), True


def compiled_block(entries, spec: dict) -> dict:
    """The ``compiled`` block for ``[(function, cubin bytes)]``: one ``cubins[]`` row per
    distinct cubin, indexed by ``kernels[i].cubin``."""
    cubins: list = []
    index: dict = {}
    kernels: list = []
    budget = {"left": CUBIN_RETURN_BUDGET_CHARS}
    for fn, data in entries:
        _check_stop("the compiled view")
        data = bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        if sha not in index:
            index[sha] = len(cubins)
            cubins.append(_cubin_row(data, sha, spec, budget))
        kernels.append({"function": fn, "cubin": index[sha]})
    return {"kind": "run_cubin_compiled@1", "cubins": cubins,
            "kernels": kernels}


_PTX_LIMIT = 256 * 1024


def target_arch_override() -> "str | None":
    """KBOX_NVRTC_TARGET_ARCH: the SM arch every compile that names none is for, whatever the GPU,
    or None."""
    return os.environ.get("KBOX_NVRTC_TARGET_ARCH") or None


def default_target_arch() -> str:
    """The SM arch a compile that names none is for: target_arch_override(), else this host's GPU
    as ``kerneltools.gpu_arch.local_device_info`` reads it. That read is cached, waits for the GPU's
    driver at most ``gpu_arch.LOCAL_PROBE_WAIT_S``, makes no CUDA context and imports no torch, so
    a server whose driver hangs answers instead of holding its one compile slot for good, as
    ``nvrtc._get_sm_arch`` did. On an event loop it never waits: it reads the probe that
    ``served_catalog.probe_device_off_loop`` awaited. Raises when neither names an arch."""
    from kerneltools import gpu_arch
    override = target_arch_override()
    if override:
        return gpu_arch.normalize_sm_arch(override)
    device = gpu_arch.local_device_info()
    if device.get("error"):
        raise RuntimeError(device["error"])
    return device["sm_arch"]


def no_target_arch_item(source: str, exc: BaseException, *, limit: "str | None" = None,
                        larger_helps: bool = False) -> dict:
    """The item of a compile that names no target_arch when default_target_arch raised ``exc``:
    which argument to pass, and the cause, naming the arch override when that is what failed.
    ``limit`` names the limit that ran out while the call waited for the GPU's driver to give the
    arch, and ``larger_helps`` says whether a larger timeout_s may get it: not when the limit is a
    ceiling that the timeout_s was cut to."""
    override = target_arch_override()
    if override:
        where = f"KBOX_NVRTC_TARGET_ARCH={override!r} is not an SM arch"
    elif limit:
        where = f"this GPU's driver did not give the default arch within {limit}"
    else:
        where = "this host has no usable GPU to take the default arch from"
    larger = ", or a larger timeout_s" if larger_helps else ""
    return {"source_sha16": hashlib.sha256(source.encode("utf-8")).hexdigest()[:16], "ok": False,
            "error": (f"{where}: pass target_arch, for example 'sm_120a' (the SM to compile for)"
                      f"{larger}. Cause: {str(exc)[-2000:]}"),
            "error_type": type(exc).__name__}


def disassemble_source(source: str, *, defines=None, func_name=None,
                       target_arch=None, include_ptx: bool = True,
                       include_sass: bool = True,
                       source_map: bool = False, math_flags=None) -> dict:
    """``disassemble_kernel`` on this host (the local backend): NVRTC-compile one source into
    the Modal CPU tier's per-item dict, SASS from ``nvdisasm -c --print-line-info``.
    ``math_flags``: the effective math switches (None: fast math)."""
    import time
    from rsi_core.mathmode import math_mode
    from .nvrtc import (WIRE_OPT_OUT, _math_opts,
                         _nvrtc_compile_with_ptx, normalize_sm_arch)
    item: dict = {"source_sha16": hashlib.sha256(
                      source.encode("utf-8")).hexdigest()[:16],
                  "ok": False}
    if not target_arch:
        try:
            target_arch = default_target_arch()
        except Exception as exc:                          # noqa: BLE001
            return no_target_arch_item(source, exc)
    try:
        arch = normalize_sm_arch(target_arch)
        item["sm_arch"] = arch
        code, is_cubin, ptx = _nvrtc_compile_with_ptx(
            source, func_name or "kernel", defines=defines, target_arch=arch,
            math_flags=math_flags)
    except Exception as exc:                              # noqa: BLE001
        item["error"] = str(exc)[-12000:]
        item["error_type"] = type(exc).__name__
        return item
    if not is_cubin:
        item["error"] = f"NVRTC returned PTX, not a cubin, for {arch}"
        item["error_type"] = "RuntimeError"
        return item
    item["ok"] = True
    item["math"] = math_mode(_math_opts(math_flags), opt_out=WIRE_OPT_OUT)
    if include_ptx and ptx is not None:
        item["ptx_bytes"] = len(ptx)
        if len(ptx) > _PTX_LIMIT:
            item["ptx_text"] = (ptx[:_PTX_LIMIT]
                                + "\n// [kbox: PTX truncated above 256 KiB]")
            item["ptx_truncated"] = True
        else:
            item["ptx_text"] = ptx
    if include_sass:
        t0 = time.monotonic()
        listing, err = nvdisasm_listing(code, ("-c", "--print-line-info"))
        if err:
            item["sass_error"] = err
            return item
        item["sass_bytes"] = len(listing)
        item["sass_disasm_s"] = round(time.monotonic() - t0, 4)
        if len(listing) > SASS_MAX_BYTES:
            item["sass_text"] = (listing[:SASS_MAX_BYTES]
                                 + "\n// [kbox: SASS truncated above 1 MiB]")
            item["sass_truncated"] = True
        else:
            item["sass_text"] = listing
        if source_map:
            _add_source_map(item, listing, source, ptx)
    return item


def _add_source_map(item: dict, listing: str, source: str, ptx: str | None) -> None:
    try:
        from ._disasm_lineinfo import (annotate_sass_with_source,
                                       has_line_info_markers)
        if not has_line_info_markers(listing):
            item["sass_source_map_unavailable"] = (
                "no nvdisasm line-info markers in SASS — the cubin carries "
                "no --generate-line-info")
            return
        ann = annotate_sass_with_source(listing, source, ptx_text=ptx)
        smap = ann.get("source_map") or []
        if not smap:
            return
        item["sass_source_map"] = smap
        if ann.get("source_text_unavailable"):
            item["sass_source_text_unavailable"] = ann["source_text_unavailable"]
        if ann.get("source_map_truncated"):
            item["sass_source_map_truncated"] = True
            item["sass_source_map_overflow"] = ann.get("source_map_overflow")
        text = ann.get("sass_source_annotated") or ""
        if len(text) > SASS_MAX_BYTES:
            item["sass_source_annotated"] = (
                text[:SASS_MAX_BYTES]
                + "\n// [kbox: annotated SASS truncated above 1 MiB]")
            item["sass_source_annotated_truncated"] = True
        else:
            item["sass_source_annotated"] = text
    except Exception as exc:                              # noqa: BLE001
        item["sass_source_map_error"] = f"{type(exc).__name__}: {exc}"


def _cubin_return(data: bytes, sha: str, budget: dict) -> dict:
    """A reusable compressed cubin within both budgets, else a capped head and identity."""
    from .one_off_run import _MAX_CUBIN_REF_BYTES
    from ._run_gpu import CUBIN_CAP_HINT
    if len(data) > _MAX_CUBIN_REF_BYTES:
        why = (f"{len(data)} bytes is over the {_MAX_CUBIN_REF_BYTES}-byte "
               "cap a cubins[i] entry may hold, so it could not be sent back" + CUBIN_CAP_HINT)
    else:
        z64 = base64.b64encode(zlib.compress(data, 9)).decode()
        if len(z64) <= budget["left"]:
            budget["left"] -= len(z64)
            return {"data_z64": z64, "sha256": sha}
        why = (f"compressed it is {len(z64)} base64 characters, over the "
               f"{budget['left']} left of this block's "
               f"{CUBIN_RETURN_BUDGET_CHARS}-character cubin budget")
    return {"capped": (f"the cubin is not returned: {why}. The same source "
                       "compiles to the same bytes (sha256 names them), so "
                       "send it as kernel_source again, or build it "
                       "yourself"),
            "sha256": sha, "bytes": len(data),
            "head": base64.b64encode(data[:_CUBIN_HEAD_BYTES]).decode()}


def _cubin_row(data: bytes, sha: str, spec: dict, budget: dict) -> dict:
    row: dict = {"sha256": sha, "bytes": len(data)}
    if data[:4] != b"\x7fELF":
        # NVRTC fell back to PTX: the driver JITs it at load, so there is no SASS here.
        row["format"] = "ptx"
        why = ("the compile produced PTX, not a cubin (the driver JIT-"
               "compiles it at load), so there is nothing to disassemble")
        for key in ("cubin", "sass", "resources"):
            if spec.get(key):
                row[f"{key}_error"] = why
        return row
    arch = _cubin_arch(data)
    if arch:
        row["sm_arch"] = arch
    if spec.get("cubin"):
        row["cubin"] = _cubin_return(data, sha, budget)
    if spec.get("sass"):
        # A personal Modal GPU worker's local disk dies with this process.
        # Reuse nvdisasm's bounded RAM memo, skipping SQLite setup and writes.
        # Preserve a caller's stricter choice to keep nothing in memory either.
        memo = (serve_mode.request_scope(True, memory=serve_mode.memo_in_ram())
                if distribution.SOURCE_DISTRIBUTION and in_modal_container() else nullcontext())
        with memo:
            listing, err = nvdisasm_listing(data)
        if err:
            row["sass_error"] = err
        else:
            if spec["sass"] == "spans":
                try:
                    text, counts = spans_text(data, listing)
                except Exception as exc:                  # noqa: BLE001
                    row["sass_error"] = (f"spans view failed: "
                                         f"{type(exc).__name__}: {exc}")
                    text, counts = None, None
                if counts is not None:
                    row["instructions"] = counts
            else:
                text = listing
            if text is not None:
                row["sass_format"] = spec["sass"]
                row["sass_bytes"] = len(text.encode())
                row["sass"], truncated = _cap(text)
                if truncated:
                    row["sass_truncated"] = True
    if spec.get("resources"):
        res, err = resource_usage(data)
        if err:
            row["resources_error"] = err
        else:
            row["resources"] = res
    return row
