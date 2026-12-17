"""The GPU a run_cubin@1 item runs on: cubin arch checks, cubin refs, device
provenance, NVML/nvidia-smi clocks and power, and the payload env allowlist."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import zlib

from typing import Any

from rsi_core.arches import device_sm_arch


def _cubin_sm_version(data: bytes):
    """The SM a cubin was built for, from ELF ``e_flags``: CUDA 12/13 put it in
    bits 8-15, very old toolchains in the low byte. None when not an ELF."""
    if len(data) < 52 or data[:4] != b"\x7fELF":
        return None
    import struct
    (e_flags,) = struct.unpack_from("<I", data, 48)
    for sm in ((e_flags >> 8) & 0xFF, e_flags & 0xFF):
        if 20 <= sm <= 200:
            return sm
    return None


# one kernel_source compiles once, one kernel slot per name; mcp/validate.py
# applies the same rule at submit time
MAX_FUNC_NAMES_PER_SOURCE = 16


def check_kernel_source_func_names(func_names, n_sources: int, *,
                                   label: str = "payload") -> None:
    """Absent, one name per source, or 1..MAX_FUNC_NAMES_PER_SOURCE distinct
    names for one source. A bare string is one name."""
    if func_names is None or isinstance(func_names, str):
        return
    if not isinstance(func_names, list) or not func_names or not all(
            isinstance(f, str) and f for f in func_names):
        raise ValueError(
            f"{label}.func_names must be a non-empty list of kernel names")
    if n_sources != 1:
        if len(func_names) != n_sources:
            raise ValueError(
                f"{label}.func_names list length mismatch: expected "
                f"{n_sources} (one per kernel_source entry), got "
                f"{len(func_names)}")
        return
    if len(func_names) > MAX_FUNC_NAMES_PER_SOURCE:
        raise ValueError(
            f"{label}.func_names names {len(func_names)} kernels; one "
            f"kernel_source can name at most {MAX_FUNC_NAMES_PER_SOURCE} "
            "(it compiles once, one kernel slot per name). Split the item.")
    dup = sorted({f for f in func_names if func_names.count(f) > 1})
    if dup:
        raise ValueError(
            f"{label}.func_names repeats {dup}: name each kernel of the "
            "source once (plan steps may launch one 'kernel': i many times)")


def _compile_named_kernels(payload, kernel_source):
    """Several func_names out of one kernel_source: compile once and give each
    name a slot holding the same bytes. Returns (kernel_source, func_names,
    defines) for the session; other shapes come back unchanged."""
    names = payload.get("func_names")
    defines = payload.get("defines")
    if payload.get("kernel_source") is None:
        return kernel_source, names, defines
    n_src = len(kernel_source) if isinstance(kernel_source, list) else 1
    check_kernel_source_func_names(names, n_src)
    if n_src != 1 or not isinstance(names, list) or len(names) == 1:
        return kernel_source, names, defines
    source = kernel_source[0] if isinstance(kernel_source, list) \
        else kernel_source
    if isinstance(defines, list):       # one source: one define set
        defines = defines[0] if len(defines) == 1 else defines
    from .nvrtc import _compile_to_cubin, resolve_math
    cubin, is_cubin = _compile_to_cubin(source, names[0], defines=defines,
                                        math_flags=resolve_math(payload.get("math")))
    if is_cubin:
        from ._compile_helpers import _cubin_entry_names, kernel_name_hint
        entries = _cubin_entry_names(cubin)
        missing = [f for f in names if f not in entries]
        if entries and missing:
            hint = kernel_name_hint(missing[0], entries)
            raise ValueError(
                f"payload.func_names {missing} are not kernels of the "
                f"compiled kernel_source; its entries are {sorted(entries)}"
                + (f". {hint}" if hint else ""))
    return [cubin] * len(names), list(names), None


def _check_cubin_arch(torch, kernel_source) -> None:
    """Refuse an arch-mismatched raw cubin before loading: ``cuModuleLoadData``
    does not JIT and its bare error code is a notorious time sink."""
    cubins = (kernel_source if isinstance(kernel_source, list)
              else [kernel_source])
    if not all(isinstance(c, (bytes, bytearray)) for c in cubins):
        return
    from rsi_core.distribution import advanced_refusal
    from rsi_core.edit_suspension import cubin_sm
    for i, c in enumerate(cubins):
        if why := advanced_refusal(cubin_sm(bytes(c))):
            raise ValueError(f"cubins[{i}]: {why}")
    maj, mnr = torch.cuda.get_device_capability(0)
    dev_sm = maj * 10 + mnr
    for i, c in enumerate(cubins):
        sm = _cubin_sm_version(bytes(c))
        if sm is None:
            continue
        # forward-only within a major generation; 'a'-suffix subtleties are the driver's call
        if sm // 10 != dev_sm // 10 or sm > dev_sm:
            raise ValueError(
                f"cubins[{i}] was compiled for sm_{sm} but this worker's "
                f"GPU ({torch.cuda.get_device_name(0)}) is sm_{dev_sm} — "
                "cubins do not JIT and only load on the same major "
                "generation at >= the cubin's minor; pick the gpu_type "
                "matching the cubin's arch (see the gpu_catalog tool) or "
                f"recompile for sm_{dev_sm}")


def _gpu_device_uuid(torch):
    """The board UUID, or None. It tells apart chips of one SKU with different
    SM harvests, so per-chip measurements stay valid. Own try: torch's
    uuid.UUID is not JSON, and a missing field must not blank the rest."""
    try:
        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:
        return None


def _gpu_num_sms(torch):
    """Own try, like the uuid: one missing attribute must not blank the rest."""
    try:
        return int(torch.cuda.get_device_properties(0).multi_processor_count)
    except Exception:
        return None


def kernel_provenance(session, entries=None) -> list[dict]:
    """Payload-local session bytes, not a CUDA-driver load attestation."""
    if entries is None:
        entries = range(session.kernel_count)
    return [{"function": session._entry_func_name(i),
             "cubin_sha256": hashlib.sha256(session._entry_value(i, "cubin")).hexdigest()}
            for i in entries]


# A failed NVML init is remembered for the process, so later samples go
# straight to the nvidia-smi fallback.
_NVML = {"lib": None, "unavailable": None, "handles": {}}


_NVML_LOCK = threading.Lock()


# NVML and the csv query fill the same (group -> name) shape.
_CLOCK_NAMES = ("graphics", "sm", "memory", "video")


_CLOCK_QUERY_FIELDS = (
    ("current", "graphics", "clocks.current.graphics"),
    ("current", "sm", "clocks.current.sm"),
    ("current", "memory", "clocks.current.memory"),
    ("current", "video", "clocks.current.video"),
    ("max", "graphics", "clocks.max.graphics"),
    ("max", "sm", "clocks.max.sm"),
    ("max", "memory", "clocks.max.memory"),
    ("applications", "graphics", "clocks.applications.graphics"),
    ("applications", "memory", "clocks.applications.memory"),
)


def _clock_value(text: str):
    text = text.strip()
    if text.endswith(" MHz"):
        text = text[:-4].strip()
    if text.isdigit():
        return int(text)
    if "N/A" in text:
        return "N/A"
    return text


def _nvml_lib():
    """The initialised pynvml, or None; called under ``_NVML_LOCK``."""
    if _NVML["lib"] is not None:
        return _NVML["lib"]
    if _NVML["unavailable"] is not None:
        return None
    try:
        import pynvml
        pynvml.nvmlInit()
    except Exception as exc:
        _NVML["unavailable"] = f"{type(exc).__name__}: {exc}"[:200]
        return None
    _NVML["lib"] = pynvml
    return pynvml


def warm_clock_sample() -> threading.Thread:
    """Start NVML on a thread, so that a new container's first clock sample finds it started, and
    return the thread. The sample itself stays where it is, after the batch. A failed start is
    remembered as unavailable, as on the sample's own path."""
    def run():
        with _NVML_LOCK:
            _nvml_lib()
    thread = threading.Thread(target=run, name="kbox-nvml-warm", daemon=True)
    thread.start()
    return thread


def _nvml_device(lib, target: str):
    handle = _NVML["handles"].get(target)
    if handle is not None:
        return handle
    handle = lib.nvmlDeviceGetHandleByUUID(target.encode())
    got = lib.nvmlDeviceGetUUID(handle)
    if isinstance(got, bytes):
        got = got.decode("ascii", errors="replace")
    if str(got).strip().lower() != target.lower():
        raise ValueError("clock query did not return exactly the requested GPU UUID")
    _NVML["handles"][target] = handle
    return handle


def _nvml_clocks(target: str) -> dict | None:
    """One in-process NVML sample, or None when NVML is unavailable.
    Raises when every clock field failed (a stale handle after a driver
    reset), so the caller takes the csv path."""
    with _NVML_LOCK:
        lib = _nvml_lib()
        if lib is None:
            return None
        handle = _nvml_device(lib, target)
        kinds = {"graphics": lib.NVML_CLOCK_GRAPHICS, "sm": lib.NVML_CLOCK_SM,
                 "memory": lib.NVML_CLOCK_MEM, "video": lib.NVML_CLOCK_VIDEO}
        out: dict = {"source": "nvml"}
        got = [0]                          # clock fields that answered

        def _field(group, name, fn, *args):
            try:
                value = int(fn(handle, *args))
                got[0] += 1
            except Exception:
                value = "N/A"
            out.setdefault(group, {})[name] = value

        for name in _CLOCK_NAMES:
            _field("current", name, lib.nvmlDeviceGetClockInfo, kinds[name])
            _field("max", name, lib.nvmlDeviceGetMaxClockInfo, kinds[name])
        for name in ("graphics", "memory"):
            _field("applications", name, lib.nvmlDeviceGetApplicationsClock,
                   kinds[name])
        try:
            out["pstate"] = f"P{int(lib.nvmlDeviceGetPerformanceState(handle))}"
        except Exception:
            pass
        if not got[0]:
            raise ValueError("NVML answered no clock field for this board")
        # read only: whether the host's admin fixed the clocks in advance (clock_lock.py)
        from .clock_lock import declared, judge, read_signals
        try:
            out["lock"] = judge(read_signals(lib, handle), declared())
        except Exception as exc:                          # noqa: BLE001  (advisory, as the rest)
            out["lock"] = {"state": "unknown", "by": [f"{type(exc).__name__}: {exc}"[:200]]}
        return out


def _smi_query_clocks(target: str, timeout_s: float) -> dict:
    """The ``nvidia-smi --query-gpu`` csv sample (no ``max.video`` there)."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        raise ValueError("nvidia-smi not on PATH")
    fields = [f for _g, _n, f in _CLOCK_QUERY_FIELDS] + ["pstate", "uuid"]
    proc = subprocess.run(
        [exe, "--query-gpu=" + ",".join(fields),
         "--format=csv,noheader,nounits", "-i", target],
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=timeout_s)
    if proc.returncode:
        raise ValueError((proc.stderr or "nvidia-smi query failed").strip()[-300:])
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise ValueError("clock query did not return exactly one GPU row")
    cells = [c.strip() for c in lines[0].split(",")]
    if len(cells) != len(fields):
        raise ValueError(f"clock query returned {len(cells)} cells, expected {len(fields)}")
    if cells[-1].lower() != target.lower():
        raise ValueError("clock query did not return exactly the requested GPU UUID")
    out: dict = {"source": "nvidia-smi"}
    for (group, name, _field), cell in zip(_CLOCK_QUERY_FIELDS, cells):
        out.setdefault(group, {})[name] = _clock_value(cell)
    pstate = cells[-2]
    if pstate and "N/A" not in pstate:
        out["pstate"] = pstate
    # the csv has no field that shows a lock, so this path claims none either way
    out["lock"] = {"state": "unknown", "by": ["read by nvidia-smi's csv, which shows no lock"]}
    return out


def _smi_clocks(device_uuid: str | None, *, scope: str, timeout_s: float = 3.0) -> dict:
    """One advisory, UUID-bound clock snapshot: NVML in-process, else the
    nvidia-smi csv (the old ``-q -x`` dump cost ~190 ms per batch)."""
    import uuid

    out = {"source": None, "scope": scope, "sampled_at_unix_s": time.time()}
    started = time.monotonic()
    try:
        # CUDA ordinal 0 need not be NVSMI ordinal 0, so bind by UUID; an
        # unmapped or MIG identity is unavailable, never a fallback board
        target = "GPU-" + str(uuid.UUID(str(device_uuid).removeprefix("GPU-")))
        out["device_uuid"] = target
        sample = None
        try:
            sample = _nvml_clocks(target)
        except Exception as exc:
            # NVML initialised but this sample failed: fall back to the csv
            out["nvml_error"] = f"{type(exc).__name__}: {exc}"[:200]
        if sample is None:
            sample = _smi_query_clocks(target, timeout_s)
        out.update(sample)
        if not any(isinstance(v, int) and not isinstance(v, bool)
                   for k in ("current", "max", "applications")
                   for v in (out.get(k) or {}).values()):
            raise ValueError("clock query returned no clock fields")
    except Exception as exc:  # advisory metadata must not invalidate a run
        out["error"] = f"{type(exc).__name__}: {exc}"[:400]
    out["sampling_ms"] = round((time.monotonic() - started) * 1000, 3)
    return out


def attach_batch_clock_snapshot(results: list) -> list:
    """One post-batch clock sample, bound to the first item's GPU UUID, on
    decoded results in place. An item on another or no UUID gets an error
    marker, never a number measured on another board."""
    snapshot = None
    sampled_uuid = None
    for result in results:
        if not isinstance(result, dict):
            continue
        gpu = result.get("gpu")
        if not isinstance(gpu, dict):
            continue
        device_uuid = gpu.get("uuid")
        if not device_uuid:
            gpu["clocks_mhz"] = {"error": "item GPU UUID unavailable"}
            continue
        if snapshot is None:
            sampled_uuid = device_uuid
            snapshot = _smi_clocks(device_uuid, scope="post_batch")
        gpu["clocks_mhz"] = (dict(snapshot) if device_uuid == sampled_uuid else
            {"error": "item GPU UUID differs from the post-batch clock sample"})
    return results


def _batch_clock_snapshot(results: list) -> list:
    """``attach_batch_clock_snapshot`` on encoded results (the Modal path);
    an item that fails to decode or re-encode keeps its bytes."""
    decoded = []
    for i, encoded in enumerate(results):
        try:
            result = json.loads(encoded)
        except Exception:
            continue
        if isinstance(result, dict) and isinstance(result.get("gpu"), dict):
            decoded.append((i, result))
    attach_batch_clock_snapshot([r for _i, r in decoded])
    for i, result in decoded:
        try:
            results[i] = json.dumps(result)
        except Exception:
            pass
    return results


def _gpu_facts(torch, device_name) -> dict:
    """``l2_bytes`` and the GPU catalog's fact values for this board, matched
    by name. Absent when unknown, never a guess from the arch."""
    out = {}
    try:
        l2 = int(getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0))
        if l2 > 0:
            out["l2_bytes"] = l2
    except Exception:                                    # noqa: BLE001
        pass
    try:
        from kerneltools.gpu_catalog import device_facts
        facts = device_facts(device_name=device_name)
        # values only: kinds and sources are one kbox_help('machine') away
        vals = {k: f["value"] for k, f in (facts or {}).items()
                if k != "device_name"}
        if vals:
            out["facts"] = vals
    except Exception:                                    # noqa: BLE001
        pass
    return out


def gpu_provenance(torch) -> dict:
    try:
        name = torch.cuda.get_device_name(0)
        maj, mnr = torch.cuda.get_device_capability(0)
        return {
            "device_name": name,
            "capability": f"{maj}.{mnr}",
            "sm_arch": device_sm_arch(name, maj, mnr),
            "uuid": _gpu_device_uuid(torch),
            # The device's SM count, not the catalog's (which once said B300 =
            # 160 for a 148-SM board): a probe indexed by %smid would wait
            # forever for SMs that do not exist.
            "num_sms": _gpu_num_sms(torch),
            **_gpu_facts(torch, name),
        }
    except Exception as exc:  # provenance must never sink a run
        return {"device_name": None, "capability": None, "sm_arch": None,
                "uuid": None, "num_sms": None,
                "error": f"{type(exc).__name__}: {exc}"}


# the MCP boundary refuses a larger eval_timeout_s rather than clamp it
EVAL_TIMEOUT_MAX_S = 60.0
#: The most an operator may raise that ceiling to, for callers above the person tier
#: (KBOX_MCP_EVAL_TIMEOUT_MAX_S, kernelbox/mcp/settings.py).
EVAL_TIMEOUT_OPERATOR_MAX_S = 120.0


def eval_timeout_max_s(payload: dict) -> float:
    """The most seconds this payload's ``eval_timeout_s`` may be: EVAL_TIMEOUT_MAX_S, unless the
    payload names a raised ceiling as ``eval_timeout_max_s``, which is honoured up to
    EVAL_TIMEOUT_OPERATOR_MAX_S. Only the MCP boundary writes that key, for an item it let past
    EVAL_TIMEOUT_MAX_S under the operator's setting, and it refuses the key in a caller's item, so
    every other payload keeps today's ceiling."""
    raised = payload.get("eval_timeout_max_s")
    if isinstance(raised, (int, float)) and not isinstance(raised, bool) and raised > EVAL_TIMEOUT_MAX_S:
        return min(float(raised), EVAL_TIMEOUT_OPERATOR_MAX_S)
    return EVAL_TIMEOUT_MAX_S


# A staged cubin reference's bytes are only visible here, so the MCP
# boundary's 10 MB b64 cap is enforced here too.
_MAX_CUBIN_REF_BYTES = 10 * 1024 * 1024

# what each cubin cap refusal (here and mcp/validate.py) says to do; the 3.1x is a test kernel of
# 32 inlined device functions built for sm_100a by nvcc 13.4, with and without -lineinfo
CUBIN_CAP_HINT = (
    ". To fit, mark the cold, big device functions __noinline__, because an inlined function's "
    "code is copied into every caller (a megakernel with all its roles inlined into one function "
    "came under the cap that way), or split the work into kernels that each build into a cubin "
    "of their own, since several entries in one cubin share its cap. -lineinfo inflates a "
    "cubin too, since it embeds the PTX text and the line tables (3.1 times, 148616 to 453464 "
    "bytes, on a test kernel), and every KernelScope build carries it for its SASS-to-source map. "
    "The cap binds the decompressed bytes, and no setting raises it: it is fixed in KernelBox's "
    "worker and MCP server")


def resolve_cubin_refs(payload: "dict[str, Any]") -> None:
    """Resolve staged-file and compressed cubin references in place to base64,
    before anything reads the list, so every consumer sees plain base64.

    Re-sending the same ~64 KB cubin inline tipped Modal's spawn-arg limit onto
    its ~0.9 s blob path. Fail closed: path gate, size cap, sha256, ELF magic.
    A missing blob raises "not found on the task-store volume", the phrase
    KernelScope's stale-staging retry matches. A corrupted blob raises "stale or
    overwritten staging", which the retry must not match: re-staging cannot heal
    it (docs/KERNELBOX_OPEN_WORK.md)."""
    cubins = payload.get("cubins_b64") if isinstance(payload, dict) else None
    if not isinstance(cubins, list):
        return
    for i, c in enumerate(cubins):
        if not isinstance(c, dict):
            continue
        label = f"cubins[{i}]"
        if "data_z64" in c:
            # b64(zlib(cubin)) + sha256 of the raw bytes keeps a fresh cubin
            # under Modal's ~8 KiB spawn-arg limit; the size cap applies while
            # decompressing, so a zlib bomb cannot allocate first
            try:
                z = base64.b64decode(c["data_z64"], validate=True)
            except (ValueError, TypeError):
                raise ValueError(f"{label}.data_z64 is not valid base64")
            d = zlib.decompressobj()
            try:
                raw = d.decompress(z, _MAX_CUBIN_REF_BYTES + 1)
            except zlib.error as exc:
                raise ValueError(f"{label}.data_z64 does not decompress: "
                                 f"{exc}") from exc
            if len(raw) > _MAX_CUBIN_REF_BYTES or not d.eof:
                raise ValueError(
                    f"{label}: compressed cubin decompresses past the "
                    f"{_MAX_CUBIN_REF_BYTES}-byte cap" + CUBIN_CAP_HINT)
            if d.unused_data or d.unconsumed_tail:
                # d.eof only says a stream ended, and the sha binds only the
                # ELF: nothing may ride along after it
                raise ValueError(
                    f"{label}.data_z64 carries "
                    f"{len(d.unused_data) + len(d.unconsumed_tail)} bytes "
                    "after the zlib stream — refused")
            sha = hashlib.sha256(raw).hexdigest()
            want = c.get("sha256")
            if not isinstance(want, str) or want.lower() != sha:
                raise ValueError(
                    f"{label}: compressed cubin has sha256 {sha[:16]}…, "
                    f"the caller expected {str(want)[:16]}…")
            if len(raw) < 4 or raw[:4] != b"\x7fELF":
                raise ValueError(
                    f"{label}: decompressed bytes do not start with ELF "
                    "magic (\\x7fELF) — not a cubin")
            cubins[i] = base64.b64encode(raw).decode()
            continue
        from .one_off_eval import _resolve_file_input_path
        from .staging_owner import public_path
        resolved = _resolve_file_input_path(c.get("file"), label=label)
        # the name the client sent, never its own directory's; the client's retry keys on it
        shown = public_path(c.get("file"))
        try:
            size = os.path.getsize(resolved)
        except OSError:
            # the staging GC can unlink after the path gate; the client's
            # retry keys on this exact phrasing
            raise ValueError(
                f"{label}.path {shown!r} not found on the "
                "task-store volume (evicted between check and read; "
                "re-stage it)")
        if size > _MAX_CUBIN_REF_BYTES:
            raise ValueError(
                f"{label}: staged cubin is {size} bytes "
                f"(max {_MAX_CUBIN_REF_BYTES})" + CUBIN_CAP_HINT)
        try:
            with open(resolved, "rb") as fh:
                raw = fh.read()
        except OSError:
            raise ValueError(
                f"{label}.path {shown!r} not found on the "
                "task-store volume (evicted between check and read; "
                "re-stage it)")
        if len(raw) != size:
            raise ValueError(f"{label}: staged cubin changed while reading")
        sha = hashlib.sha256(raw).hexdigest()
        want = c.get("sha256")
        if not isinstance(want, str) or want.lower() != sha:
            raise ValueError(
                f"{label}: staged cubin {shown!r} has sha256 "
                f"{sha[:16]}…, the caller expected "
                f"{str(want)[:16]}… — stale or overwritten staging; "
                "re-stage it")
        if len(raw) < 4 or raw[:4] != b"\x7fELF":
            raise ValueError(
                f"{label}: staged file does not start with ELF magic "
                "(\\x7fELF) — not a cubin")
        cubins[i] = base64.b64encode(raw).decode()


def _nvml_unavailable_reason() -> str:
    """The one wording the clock samples and benchmark.power both carry."""
    return ("no in-process NVML ("
            + str(_NVML["unavailable"] or "not loaded") + ")")


def _sm_clock_read(torch):
    """``(MHz, None)`` from one NVML read of the current SM clock (a whole sample took about
    35 ms), or ``(None, why)``, why in a whole sample's words; never touches the run."""
    try:
        uid = _gpu_device_uuid(torch)
        if not uid:
            return None, "the item's GPU UUID is unknown"
        import uuid as _uuid
        target = "GPU-" + str(_uuid.UUID(str(uid).removeprefix("GPU-")))
        with _NVML_LOCK:
            lib = _nvml_lib()
            if lib is None:
                return None, _nvml_unavailable_reason()
            handle = _nvml_device(lib, target)
            try:
                return int(lib.nvmlDeviceGetClockInfo(handle, lib.NVML_CLOCK_SM)), None
            except Exception:                            # noqa: BLE001 — the sample below says why
                pass
        # the whole sample tells a refused SM clock from a board that answers no clock field
        sample = _nvml_clocks(target)
        if sample is None:
            return None, _nvml_unavailable_reason()
        v = ((sample or {}).get("current") or {}).get("sm")
        if isinstance(v, int) and not isinstance(v, bool):
            return v, None
        return None, "NVML answered no current SM clock"
    except Exception as exc:                             # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"[:200]


def _sm_clock_mhz(torch):
    return _sm_clock_read(torch)[0]


def _bench_power_sampler(torch, bench, *, phased=False, poll_s=None, poll_extra=(),
                         pause_run=False):
    """``(sampler, None)``, or ``(None, {"off"|"unavailable": why})``. Never
    raises: power is advisory. ``phased`` builds the phased mode's sampler,
   which reads energy at its own edges."""
    from . import power_sampler as ps
    off = ps.off_status(bench)
    if off is not None:
        return None, off
    try:
        uid = _gpu_device_uuid(torch)
        if not uid:
            return None, {"unavailable": "the item's GPU UUID is unknown"}
        import uuid as _uuid
        target = "GPU-" + str(_uuid.UUID(str(uid).removeprefix("GPU-")))
        with _NVML_LOCK:
            lib = _nvml_lib()
            if lib is None:
                return None, {"unavailable": _nvml_unavailable_reason()}
            handle = _nvml_device(lib, target)
        if phased:
            kw = {} if poll_s is None else {"poll_s": float(poll_s)}
            return ps.PowerSampler(lib, handle, phased=True, poll_extra=tuple(poll_extra),
                                   pause_run=pause_run, **kw), None
        # the energy counter costs 2-11 ms a read: only for a window long enough
        bt = bench.get("benchtime", 1.0) if isinstance(bench, dict) else 1.0
        long_enough = (isinstance(bt, (int, float))
                       and float(bt) * 1e3 >= ps.MIN_ENERGY_WINDOW_MS)
        return ps.PowerSampler(lib, handle, energy=long_enough), None
    except ps.PowerUnavailable as exc:
        return None, {"unavailable": str(exc)[:300]}
    except Exception as exc:                             # noqa: BLE001
        return None, {"unavailable": f"{type(exc).__name__}: {exc}"[:300]}


def _power_wants_raw(bench) -> bool:
    from .power_sampler import wants_raw
    return wants_raw(bench)


def _bench_power_report(session, sampler, status, *, raw=False,
                        warm=False, launches=1) -> dict:
    """The ``benchmark.power`` block once the timed launches are done."""
    if sampler is None:
        return dict(status or {"unavailable": "no sampler"})
    try:
        busy = sum(float(x) for x in (getattr(session, "_bench_raw_ms", None) or []))
        return sampler.report(busy_ms=busy, raw=raw, warm=warm, launches=launches)
    except Exception as exc:                             # noqa: BLE001 — advisory
        return {"unavailable": f"the report failed: {type(exc).__name__}: {exc}"[:300]}
