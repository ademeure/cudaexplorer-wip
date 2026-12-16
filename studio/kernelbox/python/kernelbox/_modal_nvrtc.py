"""CPU NVRTC compilation, disassembly caching, and process resource timing helpers."""
from __future__ import annotations

import importlib
import json
import os as _os
import sys
import time
import traceback
from pathlib import Path


def _ms():
    """The facade, kernelbox.modal_sandbox, imported here if no one has yet: a CPU compiler class that a
    container unpickles by value names this module's functions, so nothing else imports the facade first."""
    return sys.modules.get("kernelbox.modal_sandbox") or importlib.import_module("kernelbox.modal_sandbox")


def _cpu_nvrtc_enter_state(obj):
    """Both CPU compilers' container start. With memory snapshots on it runs when the snapshot is
    taken, so a container restored from a snapshot does not ask again."""
    enter_t0 = time.monotonic()
    _ms()   # the facade's import here, at start and inside the snapshot, as before the split, not at the first input
    import hashlib
    # Adopt the pinned NVRTC before first load.
    from kerneltools.cuda_toolchain import ensure_nvrtc
    ensure_nvrtc(strict=False)
    from cuda.bindings import nvrtc  # noqa: F401  (load NVRTC pre-snapshot)
    obj._hashlib = hashlib
    obj._container_id = (
        _os.environ.get("MODAL_TASK_ID")
        or _os.environ.get("HOSTNAME")
        or hex(id(obj))
    )
    obj._container_enter_s = round(time.monotonic() - enter_t0, 4)
    obj._container_ready_t0 = time.monotonic()
    obj._call_count = 0


def _linux_proc_status_metrics() -> dict:
    metrics: dict[str, float] = {}
    try:
        status = Path("/proc/self/status").read_text()
    except Exception:
        return metrics
    wanted = {"VmRSS": "rss_mb", "VmHWM": "rss_high_water_mb", "VmSize": "vms_mb"}
    for line in status.splitlines():
        key, sep, rest = line.partition(":")
        if not sep or key not in wanted:
            continue
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            value_kb = float(parts[0])
        except ValueError:
            continue
        metrics[wanted[key]] = round(value_kb / 1024.0, 3)
    return metrics


def _process_resource_metrics() -> dict:
    metrics = _linux_proc_status_metrics()
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # KiB on Linux.
        metrics["ru_maxrss_mb"] = round(float(usage.ru_maxrss) / 1024.0, 3)
        metrics["user_cpu_s"] = round(float(usage.ru_utime), 4)
        metrics["system_cpu_s"] = round(float(usage.ru_stime), 4)
    except Exception:
        pass
    return metrics


def _wire_truncate(fields: dict, key: str, flag_key: str, text: str,
                   limit: int, marker: str) -> None:
    if len(text) > limit:
        fields[key] = text[:limit] + marker
        fields[flag_key] = True
    else:
        fields[key] = text


def _get_disasm_cache_dict():
    ms = _ms()
    if ms._DISASM_CACHE_DICT is None:
        ms._DISASM_CACHE_DICT = ms.modal.Dict.from_name(
            "kbox-disasm-cache", create_if_missing=True)
    return ms._DISASM_CACHE_DICT


def _disasm_cache_load(key: str) -> dict | None:
    try:
        return _get_disasm_cache_dict().get(key)
    except Exception:
        return None


def _disasm_cache_store(key: str, payload: dict) -> None:
    """Best effort: a diagnostic surface."""
    if not payload:
        return
    try:
        _get_disasm_cache_dict().put(key, payload)
    except Exception:
        pass


def _nvdisasm_tag() -> "str | None":
    """identity().tag of this container's nvdisasm, None without one: cached SASS is reused only
    under the tag of the nvdisasm that printed it."""
    try:
        from rsi_core import nvdisasm as nvd
        return nvd.identity().tag
    except Exception:  # noqa: BLE001 - no verdict: no reuse
        return None


def _disasm_cubin_to_sass(cubin: bytes,
                          *,
                          source_text: str | None = None,
                          ptx_text: str | None = None,
                          with_source_map: bool = False) -> dict:
    """Disassemble with line info through rsi_core.nvdisasm (its binary, slots, cap and store),
    without the labels that only a per-instruction table accounts for (rsi_core.nvinfo_notes);
    failures set sass_error. Budget 4 s/MiB within 10-60 s. ``ptx_text`` is the PTX of the
    compile that made ``cubin``, which ties the source map's lines to ``source_text``."""
    ms = _ms()
    from rsi_core import nvdisasm as nvd
    from rsi_core.nvinfo_notes import without_note_labels
    cubin_kb = max(1, len(cubin) // 1024)
    sass_timeout = max(10.0, min(60.0, 4.0 + cubin_kb / 256.0))
    out: dict = {"sass_disasm_timeout_s": round(sass_timeout, 2)}
    sass_t0 = time.monotonic()
    try:
        r = nvd.disasm(cubin, "-c", "--print-line-info", timeout=sass_timeout, soft=True)
    except nvd.Unavailable as exc:
        out["sass_error"] = f"nvdisasm not available in worker image: {exc}"
        return out
    except OSError as exc:                      # the input's memfd or temp file
        out["sass_error"] = f"{type(exc).__name__}: {exc}"
        return out
    if r.error in ("timeout", "admission-timeout"):
        out["sass_error"] = (f"nvdisasm timed out ({r.error}) after {sass_timeout:.1f}s on a "
                             f"{cubin_kb} KiB cubin")
        return out
    if r.error:
        out["sass_error"] = (r.stderr or r.error)[-1024:]
        out["sass_returncode"] = r.returncode
        return out
    sass_text = without_note_labels(r.text, cubin)
    # Full text to the cache; the caller caps the wire copy.
    out["sass_text_full"] = sass_text
    _wire_truncate(out, "sass_text", "sass_truncated", sass_text,
                   ms._SASS_LIMIT, "\n// [kbox: SASS truncated above 1 MiB]")
    out["sass_bytes"] = len(sass_text)
    out["sass_disasm_s"] = round(time.monotonic() - sass_t0, 4)
    if with_source_map:
        try:
            from kernelbox._disasm_lineinfo import annotate_sass_with_source, has_line_info_markers
            if has_line_info_markers(sass_text):
                annotated = annotate_sass_with_source(sass_text, source_text, ptx_text=ptx_text)
                source_map = annotated.get("source_map") or []
                if source_map:
                    out["sass_source_map"] = source_map
                    if annotated.get("source_text_unavailable"):
                        out["sass_source_text_unavailable"] = annotated["source_text_unavailable"]
                    if annotated.get("source_map_truncated"):
                        out["sass_source_map_truncated"] = True
                        out["sass_source_map_overflow"] = annotated.get("source_map_overflow")
                    annotated_full = annotated.get("sass_source_annotated") or ""
                    out["sass_source_annotated_full"] = annotated_full
                    _wire_truncate(out, "sass_source_annotated", "sass_source_annotated_truncated",
                                   annotated_full, ms._SASS_LIMIT,
                                   "\n// [kbox: annotated SASS truncated above 1 MiB]")
            else:
                out["sass_source_map_unavailable"] = (
                    "no nvdisasm line-info markers in SASS — cubin "
                    "may pre-date --generate-line-info or have been stripped")
        except Exception as exc:  # pragma: no cover — defensive
            out["sass_source_map_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _nvrtc_rejected_source(exc) -> bool:
    """Whether a compile failed because NVRTC rejected the source (NVRTC_ERROR_COMPILATION), which
    the same source fails again with in this image. Any other status, and any other failure (a
    library that did not load, memory, the jail, a transport), can pass on a retry, so it is never
    kept. NVRTC also returns NVRTC_ERROR_COMPILATION when its front end runs out of memory, with
    "catastrophic error: out of memory" in the log, so a log with a catastrophic error (which also
    names a file the include jail refused) is not kept either."""
    from kernelbox.nvrtc import NVRTC_ERROR_COMPILATION
    return getattr(exc, "nvrtc_status", None) == NVRTC_ERROR_COMPILATION \
        and "catastrophic error" not in str(exc)


def _compile_failed_item(obj, exc, nvrtc_s, *, i, force, source, sm_arch,
                         source_hash, source_bytes, labels, read_cache,
                         cache_load_s, item_t0, per_defines,
                         func_name, math_flags=None) -> dict:
    """Keep a compile error NVRTC reported (not any other failure) and build its item."""
    ms = _ms()
    failure_ref = None
    if _nvrtc_rejected_source(exc):
        failure_ref = ms._cubin_cache_store_failure(
            obj._hashlib, source, sm_arch,
            error_type=type(exc).__name__,
            error=str(exc),
            defines=per_defines,
            func_name=func_name, math_flags=math_flags)
    return {
        "index": i,
        "status": "compile_failed",
        "ok": False,
        "force": force,
        "source_sha16": source_hash,
        "source_bytes": source_bytes,
        "labels": labels[:8],
        "read_cache": read_cache,
        "cache_load_s": round(cache_load_s, 4),
        "nvrtc_s": round(nvrtc_s, 4),
        "error_type": type(exc).__name__,
        "error": str(exc)[-12000:],
        "cache_ref": failure_ref,
        "total_s": round(time.monotonic() - item_t0, 4),
    }


def _finalize_compile_timings(timings: dict, started: float, cpu_started: float,
                              resource_started: dict) -> None:
    timings["total_s"] = round(time.monotonic() - started, 4)
    cpu_s = time.process_time() - cpu_started
    timings["process_cpu_s"] = round(cpu_s, 4)
    if timings["total_s"] > 0:
        timings["avg_process_cpu_cores"] = round(cpu_s / timings["total_s"], 4)
    timings["resources_start"] = resource_started
    timings["resources_end"] = _process_resource_metrics()


def _attach_disasm_diagnostics(ms, obj, item: dict, cubin: bytes, *, hit: bool,
                               cache_ref: dict, source: str, ptx_text: str | None,
                               return_ptx: bool, return_sass: bool,
                               return_source_map: bool) -> None:
    # A hit never recompiles just to recover missing PTX.
    cubin_sha256 = obj._hashlib.sha256(cubin).hexdigest()
    cached_disasm = ms._disasm_cache_load(cache_ref) if hit else None
    # The disassembly cache shares the cubin cache's key but is written apart from
    # it, so a forced recompile without diagnostics replaces the cubin and leaves the
    # old compile's PTX and SASS behind. An entry therefore serves only the cubin
    # whose sha256 it records, and any other entry counts as no entry.
    if not isinstance(cached_disasm, dict) or cached_disasm.get("cubin_sha256") != cubin_sha256:
        cached_disasm = {}
    if hit:
        ptx_text = cached_disasm.get("ptx_text")
    tag = ms._nvdisasm_tag()
    cached_sass = (cached_disasm.get("sass_text") if tag is not None
                   and cached_disasm.get("sass_nvdisasm") == tag else None)
    if cached_sass:
        # an entry written before the worker dropped these labels still holds them
        from rsi_core.nvinfo_notes import without_note_labels
        cached_sass = without_note_labels(cached_sass, cubin)
        sass_fields = {"sass_bytes": len(cached_sass), "sass_from_cache": True}
        _wire_truncate(sass_fields, "sass_text", "sass_truncated", cached_sass,
                       ms._SASS_LIMIT, "\n// [kbox: SASS truncated above 1 MiB]")
    else:
        sass_fields = ms._disasm_cubin_to_sass(
            cubin, source_text=source, ptx_text=ptx_text, with_source_map=return_source_map)
    if return_sass and sass_fields is not None:
        item.update({k: v for k, v in sass_fields.items()
                     if k not in ("sass_text_full", "sass_source_annotated_full")})
    if return_ptx:
        if (bool(ptx_text) if hit else ptx_text is not None):
            _wire_truncate(item, "ptx_text", "ptx_truncated", ptx_text, ms._PTX_LIMIT,
                           "\n// [kbox: PTX truncated above 256 KiB]")
            item["ptx_bytes"] = len(ptx_text)
            if hit:
                item["ptx_from_cache"] = True
        elif hit:
            item["ptx_unavailable"] = (
                "cubin_cache_hit and no cached PTX for this cubin; "
                "pass force=True for a recompile that re-emits PTX")
    disasm_payload = dict(cached_disasm, cubin_sha256=cubin_sha256)
    if not hit and ptx_text is not None:
        disasm_payload["ptx_text"] = ptx_text
    if sass_fields is not None and "sass_text_full" in sass_fields:
        disasm_payload.update(sass_text=sass_fields["sass_text_full"], sass_nvdisasm=tag)
    # kept under the cubin's identity, which names what compiled it
    if disasm_payload and cache_ref["cache_key"] is not None \
            and (not hit or disasm_payload != cached_disasm):
        ms._disasm_cache_store(cache_ref, disasm_payload)


def _cpu_nvrtc_compile_payload(obj, payload_json: str) -> str:
    """One compile request."""
    ms = _ms()
    started = time.monotonic()
    cpu_started = time.process_time()
    resource_started = _process_resource_metrics()
    obj._call_count += 1
    timings = {
        "container_id": obj._container_id,
        "container_age_s": round(time.monotonic() - obj._container_ready_t0, 4),
        "container_enter_s": obj._container_enter_s,
        "container_call_index": obj._call_count,
    }
    try:
        req = json.loads(payload_json)
        from kerneltools.gpu_arch import normalize_sm_arch, sm_to_gencode_equivalent
        sm_arch = normalize_sm_arch(str(req["sm_arch"]))
        force = bool(req.get("force", False))
        read_cache = bool(req.get("read_cache", False))
        request_id = req.get("request_id")
        source_offset = req.get("source_offset")
        kernel_source = req["kernel_source"]
        sources = list(kernel_source) if isinstance(kernel_source, list) else [kernel_source]
        if len(sources) < 1 or len(sources) > 32:
            raise ValueError(f"kernel_source must contain 1..32 source strings, got {len(sources)}")
        raw_funcs = req.get("func_names")
        func_names = ([f"kernel_{i}" for i in range(len(sources))] if raw_funcs is None
                      else [raw_funcs] if isinstance(raw_funcs, str) else list(raw_funcs))
        source_labels = req.get("source_labels") or []
        if not isinstance(source_labels, list):
            source_labels = []
        defines = req.get("defines") or None
        store_async = bool(req.get("store_async", True))
        return_cubins = bool(req.get("return_cubins", False))
        return_ptx = bool(req.get("return_ptx", False))
        # Post-ptxas SASS on request: PTX is intent, not what runs.
        return_sass = bool(req.get("return_sass", False))
        # Source maps opt-in, with SASS.
        return_source_map = bool(req.get("return_source_map", False))
        max_source_bytes = 2 * 1024 * 1024
        executor, pending_stores = None, []
        import base64 as _b64
        from kernelbox.nvrtc import _math_opts, _nvrtc_compile_with_ptx, nvrtc_compile
        from rsi_core.mathmode import math_mode
        # the router's effective switches, literal; absent: fast math, the product default
        math_flags = _math_opts(req.get("math_flags"))
        math = math_mode(math_flags, opt_out='math: "ieee"')
        hits = compiled = 0
        items = []
        compile_t0 = time.monotonic()

        def _store_cubin(source_arg, sm_arg, cubin_arg, defines_arg):
            store_started = time.monotonic()
            ms._cubin_cache_store(
                obj._hashlib, source_arg, sm_arg, cubin_arg,
                defines=defines_arg, math_flags=math_flags)
            return time.monotonic() - store_started

        for i, source in enumerate(sources):
            item_t0 = time.monotonic()
            if not isinstance(source, str):
                raise ValueError(f"kernel_source[{i}] must be str, got {type(source).__name__}")
            source_bytes = len(source.encode("utf-8"))
            if source_bytes > max_source_bytes:
                raise ValueError(f"kernel_source[{i}] exceeds {max_source_bytes} bytes")
            source_hash = obj._hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
            labels = (source_labels[i] if i < len(source_labels)
                      and isinstance(source_labels[i], list) else [])
            per_defines = (defines[i] if isinstance(defines, list) and i < len(defines)
                           else defines)
            cache_t0 = time.monotonic()
            cached = (ms._cubin_cache_load(obj._hashlib, source, sm_arch, defines=per_defines,
                                            math_flags=math_flags)
                      if read_cache and not force else None)
            cache_load_s = time.monotonic() - cache_t0
            func_name = func_names[i] if i < len(func_names) else f"kernel_{i}"
            cache_ref = ms._cubin_cache_ref(
                obj._hashlib, source, sm_arch, defines=per_defines,
                func_name=func_name, math_flags=math_flags)
            hit = cached is not None
            ptx_text = None
            item = {"index": i, "status": "hit" if hit else "compiled", "ok": True,
                    "source_sha16": source_hash, "source_bytes": source_bytes,
                    "labels": labels[:8], "read_cache": read_cache,
                    "cache_load_s": round(cache_load_s, 4), "cache_ref": cache_ref,
                    "math": math}
            wants_disasm = bool(return_ptx or return_sass)
            if hit:
                hits += 1
                cubin = cached
                item["total_s"] = round(time.monotonic() - item_t0, 4)
            else:
                nvrtc_t0 = time.monotonic()
                try:
                    if wants_disasm:
                        cubin, is_cubin, ptx_text = _nvrtc_compile_with_ptx(
                            source, func_name, defines=per_defines,
                            target_arch=sm_arch, math_flags=math_flags)
                    else:
                        cubin, is_cubin = nvrtc_compile(
                            source, func_name, defines=per_defines,
                            target_arch=sm_arch, math_flags=math_flags)
                    if not is_cubin:
                        raise RuntimeError(f"NVRTC returned PTX, not cubin, for {sm_arch}")
                except Exception as exc:
                    items.append(_compile_failed_item(
                        obj, exc, time.monotonic() - nvrtc_t0,
                        i=i, force=force, source=source, sm_arch=sm_arch,
                        source_hash=source_hash, source_bytes=source_bytes,
                        labels=labels, read_cache=read_cache,
                        cache_load_s=cache_load_s, item_t0=item_t0,
                        per_defines=per_defines, func_name=func_name,
                        math_flags=math_flags))
                    continue
                compiled += 1
                item.update(force=force, bytes=len(cubin),
                            nvrtc_s=round(time.monotonic() - nvrtc_t0, 4))
            if return_cubins:
                item["cubin_b64"] = _b64.b64encode(cubin).decode("ascii")
                item["bytes"] = len(cubin)
            if wants_disasm:
                _attach_disasm_diagnostics(
                    ms, obj, item, cubin, hit=hit, cache_ref=cache_ref,
                    source=source, ptx_text=ptx_text, return_ptx=return_ptx,
                    return_sass=return_sass, return_source_map=return_source_map)
            if hit:
                items.append(item)
                continue
            if store_async and len(sources) > 1:
                if executor is None:
                    from concurrent.futures import ThreadPoolExecutor
                    executor = ThreadPoolExecutor(max_workers=2)
                item["store_async"] = True
                item["foreground_s"] = round(time.monotonic() - item_t0, 4)
                items.append(item)
                pending_stores.append((
                    len(items) - 1, item_t0,
                    executor.submit(_store_cubin, source, sm_arch, cubin, per_defines),
                ))
                continue
            item["store_s"] = round(_store_cubin(source, sm_arch, cubin, per_defines), 4)
            item["total_s"] = round(time.monotonic() - item_t0, 4)
            items.append(item)
        if pending_stores:
            wait_t0 = time.monotonic()
            for item_index, item_t0, future in pending_stores:
                items[item_index]["store_s"] = round(future.result(), 4)
                items[item_index]["total_s"] = round(time.monotonic() - item_t0, 4)
            timings["store_wait_s"] = round(time.monotonic() - wait_t0, 4)
        if executor is not None:
            executor.shutdown(wait=True)
        timings["compile_s"] = round(time.monotonic() - compile_t0, 4)
        _finalize_compile_timings(timings, started, cpu_started, resource_started)
        failed = sum(1 for item in items if isinstance(item, dict) and item.get("ok") is False)
        return json.dumps({
            "ok": failed == 0, "request_id": request_id, "source_offset": source_offset,
            "sm_arch": sm_arch, "gencode_equivalent": sm_to_gencode_equivalent(sm_arch),
            "total": len(sources), "hits": hits, "compiled": compiled, "failed": failed,
            "force": force, "read_cache": read_cache, "return_cubins": return_cubins,
            "return_ptx": return_ptx, "return_sass": return_sass,
            "items": items, "timings": timings,
        })
    except Exception as exc:
        _finalize_compile_timings(timings, started, cpu_started, resource_started)
        from kernelbox._gpu_verification import _scrubbed_tb_tail as _stt
        return json.dumps({
            "ok": False, "error": f"{type(exc).__name__}: {exc}",
            "error_type": type(exc).__name__, "traceback": _stt(traceback), "timings": timings,
        })


def _cpu_nvrtc_compile_batch(obj, payload_jsons: list[str]) -> list[str]:
    """One dynamic batch: inputs that agree on every option compile in one call; a bad or mixed
    batch compiles each input alone. A keep-nothing input never shares a call with one that
    keeps (the option must agree like the others)."""
    ms = _ms()
    if len(payload_jsons) <= 1:
        return [ms._cpu_nvrtc_compile_payload(obj, pj) for pj in payload_jsons]
    try:
        reqs = [json.loads(pj) for pj in payload_jsons]
        first = reqs[0]
        sm_arch, defines = first["sm_arch"], first.get("defines")
        bool_flags = (("force", False), ("read_cache", False), ("store_async", True),
                      ("return_cubins", False), ("return_ptx", False),
                      ("return_sass", False), ("return_source_map", False))
        sources, labels, func_names = [], [], []
        for req in reqs:
            source = req.get("kernel_source")
            if not isinstance(source, str):
                raise ValueError("batched path expects one source per input")
            if req.get("sm_arch") != sm_arch:
                raise ValueError("batched path requires one SM arch")
            for flag, default in bool_flags:
                if bool(req.get(flag, default)) != bool(first.get(flag, default)):
                    raise ValueError(f"batched path requires one {flag} value")
            if req.get("defines") != defines or req.get("math_flags") != first.get("math_flags"):
                raise ValueError("batched path requires matching defines and math_flags")
            sources.append(source)
            source_labels = req.get("source_labels") or []
            labels.append(source_labels[0] if source_labels and isinstance(source_labels[0], list) else [])
            raw_func = req.get("func_names")
            func_names.append(raw_func if isinstance(raw_func, str) else f"kernel_{len(func_names)}")
        combined = json.loads(ms._cpu_nvrtc_compile_payload(obj, json.dumps({
            "request_id": [req.get("request_id") for req in reqs],
            "sm_arch": sm_arch, "kernel_source": sources, "source_labels": labels,
            "func_names": func_names, "defines": defines,
            **{flag: bool(first.get(flag, default)) for flag, default in bool_flags},
            # absent would read as the default, fast math, whatever the inputs asked for
            "math_flags": first.get("math_flags"),
        })))
        if not combined.get("ok"):
            raise RuntimeError(combined.get("error") or "batch failed")
        base_timings = combined.get("timings") or {}
        combined_items = combined.get("items") or []
        out = []
        for i, req in enumerate(reqs):
            sub = (dict(combined_items[i]) if i < len(combined_items)
                   and isinstance(combined_items[i], dict) else {"index": i, "status": "missing"})
            sub["index"] = 0
            primary = i == 0
            timings = ({**base_timings, "dynamic_batch": True, "batch_size": len(reqs), "batch_primary": True}
                       if primary else {"container_id": base_timings.get("container_id"),
                                        "dynamic_batch": True, "batch_size": len(reqs),
                                        "batch_primary": False})
            out.append(json.dumps({
                **combined,
                "request_id": req.get("request_id"), "source_offset": req.get("source_offset"),
                "total": 1, "hits": 1 if sub.get("status") == "hit" else 0,
                "compiled": 1 if sub.get("status") == "compiled" else 0,
                "items": [sub], "timings": timings,
            }))
        return out
    except Exception:
        # A bad or mixed batch falls back to the scalar compiler's per-input errors.
        return [ms._cpu_nvrtc_compile_payload(obj, pj) for pj in payload_jsons]
