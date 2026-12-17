"""NCU-profile a pre-built cubin: the ``ncu_profile@1`` evaluator (GPU side).

One cubin plus a buffers/args launch description is compiled to the launch
plan (:func:`kernelbox.cubin_run.make_plan`) and profiled under Nsight Compute
(:func:`kernelbox.ncu_capture.profile_cubin_ncu`). JSON in, JSON out; no user
Python runs. Buffers are ``dwords`` 32-bit words, zeroed or seeded (inline
bytes, a pattern recipe, or a page_side/side_hash table measured before the
first launch); kernel replay restores them between passes. ``args`` rows are
make_plan's grammar (buffer name, int32, float32, ``{"scalar", "value"}``)
plus ``{"bytes": b64}`` / ``{"ptr": name, "offset": n}`` byte-image rows
(:func:`check_param_rows`) and ``{"tma_desc": {...}}`` rows
(:func:`check_tma_rows`).

Payload::

    {"cubins_b64": [b64], "func_names": [str],      # exactly one kernel
     "buffers": [{"name", "dwords", "seed"?, "place"?,
                  "measured_on"?: {"fill", "chip"}}],  # an sm_side map sent as seed bytes and
                                                       # its chip; measured here on another one
     "args": [...],
     "grid", "block", "smem", "launch_count", "timeout_s",
     "metrics"?: [raw ncu names],                    # default: default_metrics
     "setup"?: [{"func", "grid", "block", "smem", "args"}],  # <= 8, unprofiled
     "clock_control": "base"|"none", "measure_clock": bool,
     "cache_control": "all"|"none", "l2_start": "invalidated"|"none",
     "replay_mode": "kernel", "profile": NCU_PROFILE_MODES, "sections"?,
     "cooperative"?: bool,                           # the profiled launch only
     "smem_carveout"?: 0..100,                       # every launch (rsi_core.launch_attrs)
     "metric_instances", "return_report", "report_max_bytes",
     "report_compression", "report_sink": "inline"|"volume",
     "report_volume_root"}

Result (``ncu_profile_result@1``): raw ``metrics``, the friendly ``summary``,
``summary_header`` (the frame every number was taken in), ``gpu``,
``ncu_version`` (what ``ncu --version`` printed, or null) and ``report``. ``report`` echoes what actually ran (profile, set, sections,
cache and replay mode, sink), and always carries ``clock`` (the requested
control and the GHz derived from this run's own counters, or why not) and
``setup`` (``{"steps": 0, "ok": true}`` when none was asked: its absence means
a worker that would have ignored setup). ``cooperative: true`` launches the
profiled kernel with CU_LAUNCH_ATTRIBUTE_COOPERATIVE (``launch_plan``), and
``report.cooperative`` is true only when a launch really carried the flag; an
oversized grid fails with CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE before it runs. Missing ncu or forbidden counters
(ERR_NVGPUCTRPERM) fail with a hint, never a silent zero.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import traceback
from dataclasses import replace
from typing import Any

from ._gpu_verification import _scrubbed_tb_tail
from .clock_lock import fixed_words
from rsi_core.l2_policy import NCU_L2_START_OF
from .cubin_run import BufferSpec, make_plan
from .one_off_run import _ItemProgress, _check_cubin_arch, gpu_provenance, _smi_clocks

_MAX_NCU_BATCH_ITEMS = 8            # NCU replay is slow — small batches only
_MAX_NCU_PAYLOAD_BYTES = 48 * 1024 * 1024
_MAX_NCU_BUFFERS = 32
_MAX_NCU_ARGS = 256             # launch_plan.validate_plan's per-step cap
_MAX_NCU_METRICS = 64
_MAX_NCU_METRIC_CHARS = 256
_MAX_NCU_LAUNCH_COUNT = 1024
_MAX_NCU_SETUP_STEPS = 8            # unprofiled pre-launches per payload
# A bare CUDA entry symbol (mangled names qualify), never an ncu --kernel-name
# filter form such as `regex:...`; see _parse_setup.
_PLAIN_SYMBOL_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]{0,511}")
# The only keys the capture's report may add: the rest of the block is this
# module's request echo, and `sink` decides whether the MCP server touches the
# filesystem.
_REPORT_ARTIFACT_KEYS = frozenset({
    "available", "filename", "file_bytes", "encoding", "encoded_bytes",
    "data_b64", "omitted", "report_id", "stored_name", "relpath", "sha256",
    "note",
})
_MAX_NCU_TIMEOUT_S = 300.0
# aggregate device-buffer ceiling, as one_off_run's
_MAX_TOTAL_BUFFER_BYTES = int(os.environ.get("KBOX_NCU_MAX_TOTAL_BUFFER_BYTES", str(8 << 30)))
if _MAX_TOTAL_BUFFER_BYTES <= 0:
    raise ValueError("KBOX_NCU_MAX_TOTAL_BUFFER_BYTES must be positive")

# The default metric set: raw ncu name -> summary key. A caller's own
# ``metrics`` may name anything; the summary maps only these.
METRIC_SUMMARY_MAP = {
    "gpu__time_duration.sum": "duration_ns",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "compute_sm_pct",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active":
        "achieved_occupancy_pct",
    "l1tex__t_sector_hit_rate.pct": "l1_hit_pct",
    "lts__t_sector_hit_rate.pct": "l2_hit_pct",
    "launch__registers_per_thread": "registers_per_thread",
    "launch__waves_per_multiprocessor": "waves_per_sm",
    # max >> avg is a straggler wave or uneven split the averages cannot show
    "sm__cycles_active.min": "sm_cycles_active_min",
    "sm__cycles_active.avg": "sm_cycles_active_avg",
    "sm__cycles_active.max": "sm_cycles_active_max",
    # bytes DRAM really moved, net of L2 hits and write-back
    "dram__bytes_read.sum": "dram_bytes_read",
    "dram__bytes_write.sum": "dram_bytes_write",
}
DEFAULT_METRICS = list(METRIC_SUMMARY_MAP)

# Counters an arch uses instead of dram__bytes_{read,write}.sum. GB20x (sm_120,
# GDDR7) returns None for those, and its fbpa counters hold the same bytes
# (a 128 MiB copy read 134,224,128 B). Only measured arches: asking for a
# missing counter can fail the whole harvest.
DRAM_BYTES_STAND_INS = {
    120: {"dram__bytes_read.sum": "fbpa__dram_read_bytes.sum",
          "dram__bytes_write.sum": "fbpa__dram_write_bytes.sum"},
}


def default_metrics(cubin: bytes) -> list:
    """DEFAULT_METRICS with the cubin's arch's DRAM byte stand-ins."""
    from .one_off_run import _cubin_sm_version
    sub = DRAM_BYTES_STAND_INS.get(_cubin_sm_version(bytes(cubin)), {})
    return [sub.get(m, m) for m in DEFAULT_METRICS]


def stand_ins_for(cubin: bytes, metrics: list) -> dict:
    """{asked dram__ name: stand-in} for an explicit list on an arch that counts
    those bytes elsewhere; the asked name stays and the summary fills from the stand-in."""
    from .one_off_run import _cubin_sm_version
    sub = DRAM_BYTES_STAND_INS.get(_cubin_sm_version(bytes(cubin)), {})
    return {m: sub[m] for m in metrics if m in sub and sub[m] not in metrics}

# "metrics" (default): no --set, one replay of the requested metrics. The
# rest cost many replay passes but produce a .ncu-rep for Nsight Compute.
NCU_PROFILE_MODES = ("metrics", "sol", "kbox", "basic", "detailed", "full",
                     "full_no_pm", "roofline")
# section sets replay many times: the 60 s metrics-only default would not fit
_DEFAULT_TIMEOUT_S = 60.0
_SET_TIMEOUT_S = 180.0
_DEFAULT_REPORT_WAIT_S = 10.0
_SET_REPORT_WAIT_S = 30.0
_REPORT_COMPRESSIONS = ("none", "zlib")

# NCU pins the SM clock to base by default (1.124 GHz on B200 against 1.83-1.91
# GHz unprofiled), so bytes / (duration x an assumed boost clock) is wrong by
# that ratio; it happened twice, in opposite directions. Every run therefore
# reports its clock frame, derived from its own counters or marked unknown.
# The `.sum` cycle count is summed over SMs, so it is never a numerator.
_CLOCK_DIRECT_METRIC = "sm__cycles_elapsed.avg.per_second"
_CLOCK_CYCLES_METRIC = "sm__cycles_elapsed.avg"
_CLOCK_DURATION_METRICS = ("gpu__time_duration.sum", "gpu__time_duration.avg")
# what measure_clock adds so the frame is measured, not just declared
CLOCK_METRICS = (_CLOCK_CYCLES_METRIC, _CLOCK_DURATION_METRICS[0])

_CTRPERM_TOKEN = "ERR_NVGPUCTRPERM"
_CTRPERM_MSG = (
    "this host refused access to GPU performance counters (ERR_NVGPUCTRPERM), so "
    "Nsight Compute cannot collect metrics here. On Modal, try again and contact "
    "Modal support if it persists. On your own machine, allow counters for this user")


def _annotate_ctrperm(error: "str | None") -> "str | None":
    if error and _CTRPERM_TOKEN in error:
        return f"{_CTRPERM_MSG}. Original error: {error}"
    return error


def summarize_metrics(metrics: dict) -> dict:
    """Raw metrics -> the friendly summary; None stays None, so a failed harvest
    is never a fake 0. DRAM bytes fall back to the arch's stand-in counters."""
    out = {friendly: metrics[raw]
           for raw, friendly in METRIC_SUMMARY_MAP.items() if raw in metrics}
    for sub in DRAM_BYTES_STAND_INS.values():
        for raw, alt in sub.items():
            if alt in metrics and out.get(METRIC_SUMMARY_MAP[raw]) is None:
                out[METRIC_SUMMARY_MAP[raw]] = metrics[alt]
    return out


def absent_metrics(requested: list, metrics: dict) -> list:
    """Requested names NCU gave no number for (missing counter or n/a)."""
    return [m for m in requested if _numeric(metrics.get(m)) is None]


# Test seams: torch stays off the validation path for CPU-only consumers.
def _torch():
    import torch
    return torch


def _arch_precheck(cubins: list) -> None:
    _check_cubin_arch(_torch(), list(cubins))


def _provenance() -> dict:
    gpu = gpu_provenance(_torch())
    gpu["clocks_mhz"] = _smi_clocks(gpu.get("uuid"), scope="post_profile")
    return gpu


def _host_clock_lock() -> "dict | None":
    """The clocks the host's admin fixed, read before ncu starts: ``clocks_mhz.lock`` when it is
    locked or carries a declaration NVML disagrees with (the admin manages the clocks either way),
    else None. The arch check opened the GPU through torch just before; without torch or NVML a
    declaration alone still counts (clock_lock.declared)."""
    import sys
    from .clock_lock import declared
    torch = sys.modules.get("torch")
    lock = None
    if torch is not None:
        try:
            gpu = gpu_provenance(torch)
            lock = _smi_clocks(gpu.get("uuid"), scope="pre_profile").get("lock")
        except Exception:                                # noqa: BLE001  (the declaration decides)
            lock = None
    if isinstance(lock, dict) and (lock.get("state") == "locked" or lock.get("declared")):
        return lock
    decl, _why = declared()
    return {"state": "unknown", "declared": decl,
            "by": ["declared by the host; NVML did not answer"]} if decl else None


def _decode_cubin(payload: dict) -> "tuple[bytes, str]":
    # staged-file cubin references -> base64, as run_cubin does
    from .one_off_run import resolve_cubin_refs
    resolve_cubin_refs(payload)
    cubins_b64 = payload.get("cubins_b64")
    if not isinstance(cubins_b64, list) or len(cubins_b64) != 1 \
            or not isinstance(cubins_b64[0], str) or not cubins_b64[0]:
        raise ValueError(
            "payload.cubins_b64 must be a list with exactly ONE base64 cubin "
            "(one profile = one kernel; use the batch for multiple)")
    try:
        cubin = base64.b64decode(cubins_b64[0], validate=True)
    except Exception as exc:
        raise ValueError(f"payload.cubins_b64[0]: invalid base64: {exc}") \
            from exc
    func_names = payload.get("func_names")
    if not isinstance(func_names, list) or len(func_names) != 1 \
            or not isinstance(func_names[0], str) or not func_names[0]:
        raise ValueError(
            "payload.func_names must be a list with exactly ONE kernel "
            "symbol (matching cubins_b64)")
    return cubin, func_names[0]


def _parse_buffers(payload: dict) -> tuple[list, list]:
    raw = payload.get("buffers")
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise ValueError("payload.buffers must be a list")
    if len(raw) > _MAX_NCU_BUFFERS:
        raise ValueError(
            f"payload.buffers too long: {len(raw)} > {_MAX_NCU_BUFFERS}")
    from .one_off_run import _seed_raw_bytes
    from ._seed_device import word_seed_echo
    buffers, seeds = [], []
    total = 0
    for i, b in enumerate(raw):
        if not isinstance(b, dict) or not set(b) <= {"name", "dwords", "seed", "place",
                                                     "measured_on"}:
            raise ValueError(
                f"buffers[{i}] must be a dict with keys among "
                "{'name', 'dwords', 'seed', 'place', 'measured_on'}")
        name, dwords = b.get("name"), b.get("dwords")
        if not isinstance(name, str) or not name:
            raise ValueError(f"buffers[{i}].name must be a non-empty string")
        if not isinstance(dwords, int) or isinstance(dwords, bool) \
                or dwords < 1:
            raise ValueError(f"buffers[{i}].dwords must be a positive int")
        total += 4 * dwords
        if total > _MAX_TOTAL_BUFFER_BYTES:
            raise ValueError(
                f"buffers request {total} bytes total "
                f"(cap {_MAX_TOTAL_BUFFER_BYTES}); shrink the dwords")
    # bound the whole allocation before expanding the first seed
    for i, b in enumerate(raw):
        name, dwords = b["name"], b["dwords"]
        fill, echo = "zeros", {"source": "zeros"}
        seed = b.get("seed")
        if seed is not None:
            if not isinstance(seed, dict):
                raise ValueError(f"buffers[{i}].seed must be a dict")
            if seed.get("fill") in ("page_side", "side_hash"):
                fill, echo = _table_fill(i, seed, raw)
                buf = BufferSpec(name, dwords, fill, place=b.get("place"))
                buf.validate()
                buffers.append(buf)
                seeds.append({"name": name, **echo})
                continue
            if "file" in seed or "fill" in seed or "artifact" in seed:
                raise ValueError(f"buffers[{i}].seed requires inline bytes or a pattern")
            # A zero, constant or bits pattern is written on the device by run_cubin, as a run's
            # output seed is, with the digest hashed once per recipe; a map measured on another
            # chip needs its bytes here (_maps_measured_here).
            word_echo = None if b.get("measured_on") is not None else word_seed_echo(
                seed, nbytes=4 * dwords, label=f"buffers[{i}].seed")
            if word_echo is not None:
                buf = BufferSpec(name, dwords, {"recipe": dict(seed)}, place=b.get("place"))
                buf.validate()
                buffers.append(buf)
                seeds.append({"name": name, **word_echo})
                continue
            raw_seed, echo = _seed_raw_bytes(
                seed, nbytes=4 * dwords, label=f"buffers[{i}].seed")
            if raw_seed is not None:
                if len(raw_seed) > 4 * dwords:
                    raise ValueError(
                        f"buffers[{i}].seed decodes to {len(raw_seed)} bytes, "
                        f"buffer holds {4 * dwords}")
                fill = raw_seed
        buf = BufferSpec(name, dwords, fill, place=b.get("place"))
        buf.validate()
        buffers.append(buf)
        seeds.append({"name": name, **echo})
    return buffers, seeds


def _maps_measured_here(payload: dict, buffers: list, seeds: list) -> "dict | None":
    """The ``sm_side`` and ``sm_supplemental`` blocks of the buffers whose map was sent for
    another chip than this GPU (``buffers[i].measured_on``, as run_cubin@1's outputs name it:
    kernelbox._sm_side_run), or None when every map belongs here. Each such map is measured in
    this process before the profiled worker starts, becomes its buffer's bytes, and its seed
    echo says so; the block names the chip it replaced and carries the bytes."""
    from . import _sm_side_run
    raw = payload.get("buffers") or []
    outs = [{"seed": None, "spec": f"uint8;n={4 * b['dwords']}",
             **({"measured_on": _sm_side_run.validate_measured_on(i, b["measured_on"])}
                if b.get("measured_on") is not None else {})} for i, b in enumerate(raw)]
    bound = _sm_side_run.map_outputs(outs)
    if not bound:
        return None
    for i in bound:
        if not isinstance(buffers[i].fill, (bytes, bytearray)):
            raise ValueError(f"buffers[{i}].measured_on names the chip of a map sent as inline "
                             "seed bytes, and this buffer has none")
    # a profile runs on one GPU (ncu_capture refuses any other count), so the map has one chip
    _sm_side_run.check_layout(outs, [(None, 4 * b["dwords"]) for b in raw])
    torch = _torch()
    from ._run_gpu import _gpu_device_uuid
    moved = _sm_side_run.moved(outs, lambda: _gpu_device_uuid(torch))
    if not moved:
        return None
    blocks = _sm_side_run.note_moved(
        _sm_side_run.resolve(moved, outs, gpu=gpu_provenance(torch)), moved, outs)
    for block in blocks.values():
        for i in block["outputs"]:
            buffers[i] = replace(buffers[i], fill=outs[i]["seed"]["_resolved"])
            seeds[i] = {"name": buffers[i].name, "source": outs[i]["seed"]["fill"],
                        "sha256": block["sha256"]}
    return blocks


def _table_fill(i: int, seed: dict, raw: list) -> tuple:
    """A page_side or side_hash seed -> (BufferSpec fill, echo), measured in the
    unprofiled parent before the first launch. dwords are derived (page_side:
    ceil(table_len(target bytes) / 4); side_hash: 1); anything else refuses."""
    from .pageside import table_len
    fill = seed["fill"]
    allowed = {"fill", "buffer"} if fill == "page_side" else {"fill"}
    if set(seed) - allowed:
        raise ValueError(f"buffers[{i}].seed: {fill} takes only "
                         f"{sorted(allowed)}, not {sorted(set(seed) - allowed)}")
    dwords = raw[i]["dwords"]
    if fill == "side_hash":
        if dwords != 1:
            raise ValueError(f"buffers[{i}]: side_hash is ONE uint32 (dwords "
                             f"1), not {dwords}")
        return {"side_hash": True}, {"source": "side_hash"}
    tgt = seed.get("buffer")
    names = [b.get("name") for b in raw]
    if not isinstance(tgt, str) or tgt not in names or tgt == raw[i]["name"]:
        raise ValueError(f"buffers[{i}].seed.buffer must name another "
                         f"declared buffer, got {tgt!r}")
    t = raw[names.index(tgt)]
    if isinstance(t.get("seed"), dict) and t["seed"].get("fill") in (
            "page_side", "side_hash"):
        raise ValueError(f"buffers[{i}].seed.buffer {tgt!r} is itself a "
                         "page_side/side_hash table")
    need = -(-table_len(4 * t["dwords"]) // 4)
    if dwords != need:
        raise ValueError(
            f"buffers[{i}]: page_side of {tgt!r} ({4 * t['dwords']} bytes) is "
            f"{need} dwords (table_len {table_len(4 * t['dwords'])} bytes, "
            f"0xFF-padded); dwords {dwords} was stated")
    return {"page_side": tgt}, {"source": "page_side", "buffer": tgt}


def _check_args(raw, *, label: str) -> list:
    """Shape-check one args list; byte-image and tma rows are checked elsewhere."""
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a list")
    if len(raw) > _MAX_NCU_ARGS:
        raise ValueError(f"{label} too long: {len(raw)} > {_MAX_NCU_ARGS}")
    for i, a in enumerate(raw):
        if isinstance(a, bool):
            raise ValueError(f"{label}[{i}]: bool is ambiguous; pass an int")
        if isinstance(a, dict):
            if len(a) == 1 and ("gpu_id" in a or "num_gpu" in a) and next(iter(a.values())) in ("int32", "uint32", "int64", "uint64"):
                continue
            if "bytes" in a or "ptr" in a:
                continue   # check_param_rows owns these two row kinds
            if "tma_desc" in a:
                continue   # check_tma_rows owns this one
            if set(a) != {"scalar", "value"} \
                    or not isinstance(a.get("scalar"), str) \
                    or isinstance(a.get("value"), bool) \
                    or not isinstance(a.get("value"), (int, float)):
                raise ValueError(
                    f"{label}[{i}]: a dict arg must be exactly "
                    "{'scalar': dtype, 'value': number}, {'bytes': b64}, "
                    "{'ptr': buffer, 'offset': n} or {'tma_desc': {...}}")
        elif not isinstance(a, (str, int, float)):
            raise ValueError(
                f"{label}[{i}]: unsupported type {type(a).__name__} (expected "
                "a buffer name, int, float, {'scalar', 'value'}, {'bytes'}, "
                "{'ptr', 'offset'} or {'tma_desc'})")
    return list(raw)


# A tensor-map row is the run path's own launch-plan parameter: make_plan binds
# every buffer as an output in order, so index i is the i-th buffer, and the
# worker encodes the map against its address at launch with the encoder both
# paths share. The check here is structural; the launch plan checks geometry.
_TMA_DESC_KEYS = frozenset({
    "kind", "index", "dtype", "shape", "box_shape", "strides",
    "elem_strides", "swizzle", "l2_promo", "oob_fill", "interleave",
    "offset"})
_TMA_DESC_REQUIRED = ("kind", "index", "dtype", "shape", "box_shape")
# the kernelParams launch path's cap (kbox_protocol.h)
_MAX_TMA_KERNEL_PARAMS = 64


def check_tma_rows(args: list, n_buffers: int, *, label: str) -> int:
    """Check one args list's ``{"tma_desc"}`` rows -> how many there are: launch-plan
    keys only, kind "output", a declared buffer index, a valid offset, no
    ``{"bytes"}`` image in the same list, at most 64 rows. The MCP validator
    and the worker both call it."""
    n = 0
    for i, a in enumerate(args):
        if not isinstance(a, dict) or "tma_desc" not in a:
            continue
        if set(a) != {"tma_desc"}:
            raise ValueError(
                f"{label}[{i}]: a tensor-map row is exactly "
                f"{{'tma_desc': {{...}}}}, got keys {sorted(a)}")
        d = a["tma_desc"]
        if not isinstance(d, dict):
            raise ValueError(f"{label}[{i}].tma_desc must be a dict")
        unknown = set(d) - _TMA_DESC_KEYS
        missing = [k for k in _TMA_DESC_REQUIRED if k not in d]
        if unknown or missing:
            raise ValueError(
                f"{label}[{i}].tma_desc: unknown keys {sorted(unknown)}, "
                f"missing {missing} (keys: {sorted(_TMA_DESC_KEYS)})")
        if d["kind"] != "output":
            raise ValueError(
                f"{label}[{i}].tma_desc.kind must be 'output' (every profile "
                f"buffer is an output), got {d['kind']!r}")
        idx = d["index"]
        if isinstance(idx, bool) or not isinstance(idx, int) \
                or not 0 <= idx < n_buffers:
            raise ValueError(
                f"{label}[{i}].tma_desc.index must be a declared buffer's "
                f"position 0..{n_buffers - 1}, got {idx!r}")
        if "offset" in d:
            from ._tma_geometry import check_tma_offset
            check_tma_offset(d["offset"], d.get("interleave", 0) or 0,
                             what=f"{label}[{i}].tma_desc")
        n += 1
    if n and any(isinstance(a, dict) and "bytes" in a for a in args):
        raise ValueError(
            f"{label} mixes {{'tma_desc'}} rows with a {{'bytes'}} byte "
            "image; an image carries its maps as bytes and address rows")
    if n and len(args) > _MAX_TMA_KERNEL_PARAMS:
        raise ValueError(
            f"{label} has {len(args)} parameters with a tensor map: the "
            f"kernelParams launch path holds at most {_MAX_TMA_KERNEL_PARAMS}")
    return n


def _tma_binding(step: int, desc: dict) -> dict:
    return {"step": step, "kind": desc.get("kind"), "index": desc.get("index"),
            "offset": desc.get("offset", 0)}


def tma_bindings(steps) -> list:
    """``[{step, kind, index, offset}]`` of every tensor map in the plan the
    worker profiles (``report.tma_desc_maps``); the MCP gate holds it to
    :func:`payload_tma_bindings`."""
    return [_tma_binding(si, p["tma_desc"])
            for si, st in enumerate(steps or ())
            for p in st.get("params") or ()
            if isinstance(p, dict) and isinstance(p.get("tma_desc"), dict)]


def payload_tma_bindings(payload: dict) -> list:
    """The tensor-map rows a payload sends, in plan step order."""
    rows = [s.get("args") or () for s in payload.get("setup") or ()]
    rows.append(payload.get("args") or ())
    return [_tma_binding(si, a["tma_desc"])
            for si, args in enumerate(rows) for a in args
            if isinstance(a, dict) and isinstance(a.get("tma_desc"), dict)]


# An imported kernel replays its captured parameter buffer byte for byte
# (kernelscope IMPORT_BINARY.md §8.5): gaps ride as {"bytes"} rows, address
# fields as {"ptr", "offset"} rows. The packer pads a misaligned row, which
# would shift every later byte of an image, so an image must need no padding;
# the check uses the packer's own arithmetic.
# CUDA's parameter ceiling on sm_70+ with CUDA >= 12.1 is 32764 bytes.
MAX_PARAM_IMAGE_BYTES = 32764
_MAX_PARAM_ROWS = 256
_MAX_PARAM_BYTES_ROW_B64 = 4 * ((MAX_PARAM_IMAGE_BYTES + 2) // 3)


def _row_size_align(a, i: int, label: str) -> "tuple[int, int]":
    """(size, natural alignment) the packer gives one row."""
    if isinstance(a, str):
        return 8, 8                       # a buffer's device pointer
    if isinstance(a, (int, float)):
        return 4, 4                       # int32 / float32 (make_plan)
    if "bytes" in a:
        return len(base64.b64decode(a["bytes"], validate=True)), 1
    if "ptr" in a:
        return 8, 8
    dtype = a.get("gpu_id", a.get("num_gpu", a.get("scalar")))
    if dtype == "bool":
        return 1, 1
    import numpy as np
    try:
        size = np.dtype(dtype).itemsize
    except TypeError as exc:
        raise ValueError(
            f"{label}[{i}].scalar: unknown dtype {dtype!r}") from exc
    return size, min(size, 8)


def cooperative_echo_gate(result: object, payload: dict) -> None:
    """Fail a success that asked for a cooperative launch without ``report.cooperative: true``: a
    worker or server that predates the field launches plainly, where grid.sync() is no barrier.
    The MCP server applies it to each result, and kbox profile and climb why --ncu again, since an
    older server profiles a cooperative item plainly and says ok."""
    if not payload.get("cooperative") or not isinstance(result, dict) \
            or result.get("ok") is not True:
        return
    rep = result.get("report")
    if isinstance(rep, dict) and rep.get("cooperative") is True:
        return
    result["ok"] = False
    result["error"] = ("this request asked for a cooperative launch but KernelBox returned no "
                       "report.cooperative echo: it predates the field and launched the kernel "
                       "plainly, so these numbers are not the cooperative kernel's; redeploy it")
    result["error_type"] = "CooperativeNotConfirmed"
    result["error_stage"] = "profile"


def smem_carveout_echo_gate(result: object, payload: dict) -> None:
    """Fail a success that asked for ``smem_carveout`` without ``report.smem_carveout`` naming the
    value and at least one launch: an older server or worker profiles with the driver's split."""
    from rsi_core.launch_attrs import smem_carveout as _carveout
    want = payload.get("smem_carveout")
    want = None if want is None else _carveout(want)
    if want is None or not isinstance(result, dict) or result.get("ok") is not True:
        return
    rep = result.get("report")
    echo = rep.get("smem_carveout") if isinstance(rep, dict) else None
    if isinstance(echo, dict) and echo.get("value") == want and echo.get("launches"):
        return
    result["ok"] = False
    result["error"] = ("this request asked for smem_carveout but KernelBox returned no "
                       "report.smem_carveout echo with a launch that carried it: it profiled with "
                       "the driver's own shared-memory split; redeploy it")
    result["error_type"] = "SmemCarveoutNotConfirmed"
    result["error_stage"] = "profile"


def check_param_rows(args: list, buffer_bytes: dict, *, label: str) -> "dict | None":
    """Check one args list's byte-image rows against ``{buffer name: bytes}``
    -> the image layout ``{"size", "ptrs", "bytes_rows"}``, or None without a
    ``{"bytes"}`` row. An image may need no alignment padding and holds at
    most MAX_PARAM_IMAGE_BYTES. The MCP validator and the worker both call it."""
    has_bytes = False
    for i, a in enumerate(args):
        if not isinstance(a, dict):
            continue
        if "bytes" in a:
            if set(a) != {"bytes"}:
                raise ValueError(
                    f"{label}[{i}]: a bytes row is exactly {{'bytes': b64}}, "
                    f"got keys {sorted(a)}")
            b = a["bytes"]
            if not isinstance(b, str) or not b:
                raise ValueError(
                    f"{label}[{i}].bytes must be a non-empty base64 string")
            if len(b) > _MAX_PARAM_BYTES_ROW_B64:
                raise ValueError(
                    f"{label}[{i}].bytes is {len(b)} base64 chars; a "
                    f"parameter buffer holds at most {MAX_PARAM_IMAGE_BYTES} "
                    "bytes")
            try:
                raw = base64.b64decode(b, validate=True)
            except Exception as exc:
                raise ValueError(
                    f"{label}[{i}].bytes: invalid base64: {exc}") from exc
            if not raw:
                raise ValueError(f"{label}[{i}].bytes decodes to 0 bytes")
            has_bytes = True
        elif "ptr" in a:
            if not set(a) <= {"ptr", "offset"}:
                raise ValueError(
                    f"{label}[{i}]: a ptr row is {{'ptr': buffer name, "
                    f"'offset': n}}, got keys {sorted(a)}")
            name = a["ptr"]
            if not isinstance(name, str) or name not in buffer_bytes:
                raise ValueError(
                    f"{label}[{i}].ptr {name!r} is not a declared buffer "
                    f"name {sorted(buffer_bytes)}")
            off = a.get("offset", 0)
            # a captured pointer may sit one past its allocation's end (§8.5)
            if isinstance(off, bool) or not isinstance(off, int) \
                    or not 0 <= off <= buffer_bytes[name]:
                raise ValueError(
                    f"{label}[{i}].offset must be an int in [0, "
                    f"{buffer_bytes[name]}] (within buffer {name!r}), "
                    f"got {off!r}")
    if not has_bytes:
        return None
    if any(isinstance(a, dict) and "tma_desc" in a for a in args):
        # check_tma_rows' refusal first: the layout has no size for a map row
        raise ValueError(
            f"{label} mixes {{'tma_desc'}} rows with a {{'bytes'}} byte "
            "image; an image carries its maps as bytes and address rows")
    if len(args) > _MAX_PARAM_ROWS:
        raise ValueError(
            f"{label} has {len(args)} rows; a launch step takes at most "
            f"{_MAX_PARAM_ROWS}")
    pos = ptrs = nbytes_rows = 0
    for i, a in enumerate(args):
        size, align = _row_size_align(a, i, label)
        if pos % align:
            raise ValueError(
                f"{label}[{i}] starts at byte {pos}, which is not "
                f"{align}-aligned: the packer would insert "
                f"{align - pos % align} padding byte(s) and shift every "
                "later byte of the image. Put the gap in the previous "
                "{'bytes'} row.")
        pos += size
        if isinstance(a, str) or (isinstance(a, dict) and "ptr" in a):
            ptrs += 1
        elif isinstance(a, dict) and "bytes" in a:
            nbytes_rows += 1
    if pos > MAX_PARAM_IMAGE_BYTES:
        raise ValueError(
            f"{label} packs to {pos} bytes; a kernel's parameter buffer "
            f"holds at most {MAX_PARAM_IMAGE_BYTES}")
    return {"size": pos, "ptrs": ptrs, "bytes_rows": nbytes_rows}


def plan_rows(args: list, index: dict) -> list:
    """``{"ptr": name, "offset": n}`` rows in make_plan's grammar (every buffer is an output)."""
    out = []
    for a in args:
        if isinstance(a, dict) and "ptr" in a:
            out.append({"ptr": "output", "idx": index[a["ptr"]],
                        "offset": int(a.get("offset", 0))})
        else:
            out.append(a)
    return out


def _parse_args(payload: dict) -> list:
    return _check_args(payload.get("args"), label="args")


def _check_smem(raw, *, label: str) -> int:
    if not isinstance(raw, int) or isinstance(raw, bool) \
            or not 0 <= raw <= (228 << 10):
        raise ValueError(f"{label} must be an int 0..{228 << 10} bytes")
    return raw


def _parse_setup(payload: dict, profiled: str) -> list:
    """``payload.setup`` -> make_plan setup steps. Refuses a setup launch of
    the profiled kernel itself, which ncu's name match (on the mangled
    symbol) would profile instead."""
    raw = payload.get("setup")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("payload.setup must be a list of pre-launch steps")
    if len(raw) > _MAX_NCU_SETUP_STEPS:
        raise ValueError(
            f"payload.setup too long: {len(raw)} > {_MAX_NCU_SETUP_STEPS}")
    # Only ncu's --kernel-name filter keeps setup launches out of the profile,
    # and whether a filter expression (`regex:gemv.*`) also matches a setup
    # kernel is undecidable here: guessing wrong profiles the setup kernel as
    # the measurement. Direct worker payloads skip the MCP symbol check, so
    # refuse here, and only when setup is present.
    if raw and not _PLAIN_SYMBOL_RE.fullmatch(profiled):
        raise ValueError(
            f"payload.func_names[0] {profiled!r} looks like an ncu "
            "--kernel-name filter expression, not a plain kernel symbol. A "
            "setup plan requires a plain symbol (letters/digits/_/$, not "
            "starting with a digit; C++-mangled names qualify): whether ncu's "
            "filter would also select a SETUP launch cannot be decided for an "
            "expression, and guessing wrong means ncu profiles the setup "
            "kernel and reports it as the measurement.")
    steps = []
    for i, s in enumerate(raw):
        if not isinstance(s, dict) \
                or not set(s) <= {"func", "grid", "block", "smem", "args"}:
            raise ValueError(
                f"setup[{i}] must be a dict with keys among "
                "{'func', 'grid', 'block', 'smem', 'args'}")
        fn = s.get("func")
        if not isinstance(fn, str) or not fn:
            raise ValueError(
                f"setup[{i}].func must be a non-empty kernel symbol")
        if fn == profiled:
            raise ValueError(
                f"setup[{i}].func {fn!r} is the profiled kernel itself — "
                "ncu matches launches by NAME, so this setup launch would be "
                "profiled instead of the real one; launch a distinctly named "
                "twin for setup")
        steps.append({
            "kernel": fn,
            "grid": s.get("grid", 1),
            "block": s.get("block", 256),
            "smem": _check_smem(s.get("smem", 0), label=f"setup[{i}].smem"),
            "args": _check_args(s.get("args"), label=f"setup[{i}].args"),
        })
    return steps


def _default_clock_control() -> str:
    """Modal's hosts allow GPU counters and refuse to change the clocks, so a
    profile there leaves them alone. Elsewhere ncu pins the base clock."""
    return "none" if os.environ.get("MODAL_IS_REMOTE") == "1" else "base"


def _parse_clock_control(payload: dict) -> str:
    """A whitelisted ncu ``--clock-control`` (the value reaches the command
    line); absent is this host's default."""
    from .ncu_capture import NCU_CLOCK_CONTROLS
    value = payload.get("clock_control", _default_clock_control())
    if value not in NCU_CLOCK_CONTROLS:
        raise ValueError(
            f"payload.clock_control must be one of {list(NCU_CLOCK_CONTROLS)}: "
            '"base" (NCU pins the SM clock to base, the default outside '
            'Modal) or "none" (clocks may boost, the frame an unprofiled '
            "run executes in, the default on Modal) — a whitelist, because the value reaches the "
            "ncu command line")
    return value


def _parse_measure_clock(payload: dict) -> bool:
    want = payload.get("measure_clock", False)
    if not isinstance(want, bool):
        raise ValueError("payload.measure_clock must be a bool")
    return want


def _parse_cache_control(payload: dict) -> str:
    """A whitelisted ncu ``--cache-control``; absent is "all", the historical
    run. ``payload.l2_start`` names the same frame and must agree."""
    from .ncu_capture import NCU_CACHE_CONTROLS
    from rsi_core.l2_policy import ncu_cache_control
    value = payload.get("cache_control", "all")
    if value not in NCU_CACHE_CONTROLS:
        raise ValueError(
            f"payload.cache_control must be one of {list(NCU_CACHE_CONTROLS)}: "
            '"all" (default: ncu flushes and invalidates the caches before '
            'every replay pass) or "none" (each pass starts from the previous '
            "pass's cache state) — a whitelist, because the value reaches the "
            "ncu command line")
    if payload.get("l2_start") is not None:
        want = ncu_cache_control(payload["l2_start"])
        if "cache_control" in payload and want != value:
            raise ValueError(
                f"payload.l2_start {payload['l2_start']!r} is cache_control "
                f"{want!r}, but payload.cache_control is {value!r}: send one")
        value = want
    return value


def _parse_replay_mode(payload: dict) -> str:
    """The ncu ``--replay-mode`` this runner can honour."""
    from .ncu_capture import NCU_REPLAY_MODES
    value = payload.get("replay_mode", "kernel")
    if value not in NCU_REPLAY_MODES:
        raise ValueError(
            f"payload.replay_mode must be one of {list(NCU_REPLAY_MODES)}, got "
            f"{value!r}: application/app-range replay relaunch the profiled "
            "process per pass, which this runner's socket-driven worker "
            "daemon cannot re-run, and range replay would measure the buffer "
            "seeding, setup launches and readback together with the kernel")
    return value


# the L2 state each cache mode means for a replay pass (summary_header, MCP help)
_CACHE_START_STATE = {
    "all": "caches flushed and invalidated before every replay pass",
    "none": ("caches left alone: each replay pass starts from the previous "
             "pass's cache state, not the state before the first launch"),
}


# Why a profile that asked for no clock_control ran with clocks free (report.clock.fallback)
_CLOCK_REFUSED = ("this host refused to lock the GPU clocks (ncu: LockingClocksFailed), so the "
                  "profile ran again with clock_control 'none': clocks free to boost, as an "
                  "unprofiled run executes, not pinned to base")
# a profile that did not try: the refusal was another profile's, in this process or, through the
# router's memory, another single-use container of the same GPU type
_CLOCK_REFUSED_EARLIER = ("a host of this GPU type refused to lock the GPU clocks within the last hour "
                          "(ncu: LockingClocksFailed), so this profile did not try and ran with "
                          "clock_control 'none': clocks free to boost, as an unprofiled run executes, "
                          "not pinned to base")
_CLOCK_REFUSED_EXPLICIT = (" -- this host refuses to lock the GPU clocks, so clock_control {!r} "
                           "cannot run here: ask for clock_control 'none', or leave it out and "
                           "the profile runs with clocks free and says so in its summary_header")
_CLOCK_FIXED_EXPLICIT = ("clock_control {!r} refused: this host's admin fixed the GPU clocks ({}), and "
                         "ncu's {!r} would move them for every user of this GPU. Leave clock_control "
                         "out or send 'none': the profile then runs at the fixed clocks and says so")


def summary_header(*, clock: dict, cache_control: str, replay_mode: str,
                   profile: str, launch_count: int) -> str:
    """One line of the frame every summary number was taken in: clock (and
    measured GHz), cache mode, replay mode, collection. Built from what was
    applied, never from the request."""
    control = clock.get("control")
    fb = clock.get("fallback")
    fixed = clock.get("fixed")
    if isinstance(fixed, dict):
        control = f"{control}, fixed by the host at {fixed_words(fixed)}"
        if clock.get("held") is False:
            control += f" ({clock.get('held_why')})"
    elif fb and isinstance(fb, dict) and fb.get("attempted") is False:
        control = (f"{control}, because a host of this GPU type refused to lock it at base within "
                   "the last hour (LockingClocksFailed)")
    elif fb:
        control = f"{control}, because the host refused to lock it at base (LockingClocksFailed)"
    ghz = clock.get("ghz")
    if clock.get("measured") and isinstance(ghz, (int, float)):
        clock_s = f"SM clock {control} ({ghz:.3f} GHz measured)"
    else:
        clock_s = (f"SM clock {control} (GHz not measured; "
                   "measure_clock=true collects it)")
    what = "metrics only" if profile == "metrics" else f"profile {profile}"
    launches = f"{launch_count} launch" + ("es" if launch_count != 1 else "")
    return (f"ncu {replay_mode} replay, {launches}, {what} | {clock_s} | "
            f"cache_control {cache_control}: "
            f"{_CACHE_START_STATE.get(cache_control, cache_control)} "
            f"(l2_start {NCU_L2_START_OF.get(cache_control, '?')})")


def _numeric(value):
    """A dividable metric value, or None: NCU returns None or '(!) n/a' for absent counters."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def derive_clock(metrics: dict, control: str, *,
                 measure_clock: bool = False) -> dict:
    """The clock frame of this run: ``control`` echoed always, ``ghz`` from
    the same run's counters (cycles/s, else cycles / duration) or ``measured``
    False with the ``reason`` and ``needs_metrics``."""
    out: dict = {"control": control, "measure_clock": measure_clock,
                 "measured": False, "ghz": None}
    hz = _numeric(metrics.get(_CLOCK_DIRECT_METRIC))
    if hz is not None and hz > 0:
        out.update(measured=True, ghz=round(hz / 1e9, 6),
                   source=_CLOCK_DIRECT_METRIC)
        return out
    cycles = _numeric(metrics.get(_CLOCK_CYCLES_METRIC))
    if cycles is not None and cycles > 0:
        for dm in _CLOCK_DURATION_METRICS:
            ns = _numeric(metrics.get(dm))
            if ns is not None and ns > 0:
                # cycles / ns is GHz
                out.update(measured=True, ghz=round(cycles / ns, 6),
                           source=f"{_CLOCK_CYCLES_METRIC} / {dm}",
                           cycles=cycles, duration_ns=ns)
                return out
    # Name which counter is missing and tell "never collected" from "no value
    # back": the default set has the duration but not the cycles, and they
    # need different fixes.
    absent = [m for m in CLOCK_METRICS if m not in metrics]
    unusable = [m for m in (_CLOCK_DIRECT_METRIC, _CLOCK_CYCLES_METRIC,
                            *_CLOCK_DURATION_METRICS)
                if m in metrics and _numeric(metrics.get(m)) is None]
    parts = []
    if absent:
        parts.append("the metric set that ran does not contain "
                     + ", ".join(absent))
    if unusable:
        parts.append("ncu returned no usable value for " + ", ".join(unusable))
    if not parts:
        parts.append("the clock counters are present but cannot be divided "
                     "(a non-positive cycle count or duration)")
    out["reason"] = (
        "; ".join(parts) + ". This run's clock is UNKNOWN: quote the control "
        f"({control!r}) and re-run with measure_clock=true — never substitute "
        "an assumed frequency.")
    out["missing_metrics"] = absent
    out["needs_metrics"] = list(CLOCK_METRICS)
    return out


def _parse_metrics(payload: dict) -> list:
    raw = payload.get("metrics")
    if raw is None:
        return []           # the default set, chosen for the cubin's arch
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "payload.metrics must be a non-empty list of RAW ncu metric "
            "names when provided (omit for the default SpeedOfLight set)")
    if len(raw) > _MAX_NCU_METRICS:
        raise ValueError(
            f"payload.metrics too long: {len(raw)} > {_MAX_NCU_METRICS}")
    for i, m in enumerate(raw):
        if not isinstance(m, str) or not m \
                or len(m) > _MAX_NCU_METRIC_CHARS \
                or any(c.isspace() for c in m) or "," in m:
            raise ValueError(
                f"metrics[{i}] must be one raw ncu metric name (no "
                "whitespace/commas, <= "
                f"{_MAX_NCU_METRIC_CHARS} chars)")
    return list(raw)


def _parse_profile_mode(payload: dict) -> "tuple[str, str, list]":
    """(mode, ncu_set, sections) exactly as NCU receives them, so the echo
    cannot describe a run that did not happen. ``mode`` is the request
    (``report.profile``). The sol and kbox aliases resolve here to section
    lists with no --set, and explicit sections merge onto a preset rather
    than replace it."""
    from ._ncu_profile import _NCU_SET_ALIASES
    mode = payload.get("profile", "metrics")
    if not isinstance(mode, str) or mode.lower() not in NCU_PROFILE_MODES:
        raise ValueError(
            f"payload.profile must be one of {list(NCU_PROFILE_MODES)}, got "
            f"{mode!r} ('metrics' is the cheap metrics-only default)")
    mode = mode.lower()
    sections = payload.get("sections")
    if sections is None:
        sections = []
    if isinstance(sections, str):
        sections = [sections]
    if not isinstance(sections, list) or len(sections) > 64:
        raise ValueError(
            "payload.sections must be a string or a list of at most 64 ncu "
            "section names")
    from ._ncu_profile import NCU_SECTIONS
    for i, s in enumerate(sections):
        if s not in NCU_SECTIONS:
            raise ValueError(
                f"sections[{i}]: {str(s)[:64]!r} is not an ncu section; the sections are "
                f"{list(NCU_SECTIONS)}")
    # "metrics" is spelled "" for normalize_ncu_config: no --set
    kind, preset = _NCU_SET_ALIASES.get(mode, ("set", None))
    if kind == "section" and preset:
        # an alias: the preset first, so the name runs what it promises
        merged = list(preset) + [s for s in sections if s not in preset]
        return mode, "", merged
    return mode, ("" if mode == "metrics" else mode), list(sections)


def _parse_report_options(payload: dict) -> dict:
    """Raw .ncu-rep retrieval options; omitting all of them is the historical run."""
    from .ncu_capture import DEFAULT_REPORT_MAX_BYTES, MAX_REPORT_MAX_BYTES
    want = payload.get("return_report", False)
    if not isinstance(want, bool):
        raise ValueError("payload.return_report must be a bool")
    max_bytes = payload.get("report_max_bytes", DEFAULT_REPORT_MAX_BYTES)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) \
            or not 1 <= max_bytes <= MAX_REPORT_MAX_BYTES:
        raise ValueError(
            "payload.report_max_bytes must be an int in "
            f"[1, {MAX_REPORT_MAX_BYTES}] (50 MiB, the most the server files "
            "and the KernelScope serve fetches)")
    comp = payload.get("report_compression", "none")
    if comp not in _REPORT_COMPRESSIONS:
        raise ValueError(
            "payload.report_compression must be one of "
            f"{list(_REPORT_COMPRESSIONS)}")
    # "volume" stages the report on the task-store volume and returns its id:
    # the only way a multi-MB report survives the result leg. Opt-in, so a
    # live serve keeps working mid-redeploy.
    from .ncu_capture import REPORT_SINKS, REPORT_VOLUME_ROOT
    sink = payload.get("report_sink", "inline")
    if sink not in REPORT_SINKS:
        raise ValueError(
            f"payload.report_sink must be one of {list(REPORT_SINKS)}: "
            "'inline' (default) base64s the report into the result, "
            "'volume' writes it to the shared volume and returns its id")
    # default: the worker's task-store root (KBOX_ONE_OFF_FILE_ROOT), else Modal's mount
    root = payload.get("report_volume_root",
                       os.environ.get("KBOX_ONE_OFF_FILE_ROOT") or REPORT_VOLUME_ROOT)
    if not isinstance(root, str) or not root.startswith("/"):
        raise ValueError(
            "payload.report_volume_root must be an absolute path")
    from .ncu_capture import MAX_INLINE_REPORT_BYTES
    if sink == "inline" and max_bytes > MAX_INLINE_REPORT_BYTES:
        raise ValueError(
            f"payload.report_max_bytes {max_bytes} is over the inline sink's "
            f"{MAX_INLINE_REPORT_BYTES} (24 MiB, what fits the GPU result); "
            "report_sink='volume' takes up to 50 MiB")
    return {"return_report": want, "report_max_bytes": int(max_bytes),
            "report_compression": comp, "report_sink": sink,
            "report_volume_root": root}


def evaluate_ncu_payload(payload: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    timings: dict[str, Any] = {}
    try:
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dict")
        if payload.get("exec_side") is not None:
            # dropping the key would profile the whole GPU under a one-domain ask
            raise ValueError("exec_side is not supported by ncu_profile@1: it profiles on "
                             "the whole GPU")
        cubin, func_name = _decode_cubin(payload)
        args = _parse_args(payload)
        metrics = _parse_metrics(payload) or default_metrics(cubin)
        setup = _parse_setup(payload, func_name)
        clock_control = _parse_clock_control(payload)
        cache_control = _parse_cache_control(payload)
        replay_mode = _parse_replay_mode(payload)
        cooperative = payload.get("cooperative", False)
        if not isinstance(cooperative, bool):
            raise ValueError("payload.cooperative must be a bool")
        carveout = None
        if payload.get("smem_carveout") is not None:
            from rsi_core.launch_attrs import smem_carveout as _carveout
            carveout = _carveout(payload["smem_carveout"], "payload.smem_carveout")
        metric_instances = payload.get("metric_instances", False)
        if not isinstance(metric_instances, bool):
            raise ValueError("payload.metric_instances must be a bool")
        measure_clock = _parse_measure_clock(payload)
        if measure_clock:
            # opt-in: extra counters can cost replay passes, and an
            # unresolved metric fails the whole harvest on some arches
            metrics = metrics + [m for m in CLOCK_METRICS if m not in metrics]
            if len(metrics) > _MAX_NCU_METRICS:
                raise ValueError(
                    f"payload.metrics + the clock counters is {len(metrics)} "
                    f"names, over the {_MAX_NCU_METRICS} cap; drop one or "
                    "unset measure_clock")
        # an explicit dram__bytes list on an arch without them also collects
        # the stand-ins, last, so they never take a clock counter's slot
        stand_ins = stand_ins_for(cubin, metrics)
        if stand_ins and len(metrics) + len(stand_ins) <= _MAX_NCU_METRICS:
            metrics = metrics + list(stand_ins.values())
        else:
            stand_ins = {}
        mode, ncu_set, sections = _parse_profile_mode(payload)
        report_opts = _parse_report_options(payload)
        heavy = bool(ncu_set or sections)

        launch_count = payload.get("launch_count", 1)
        if not isinstance(launch_count, int) or isinstance(launch_count, bool) \
                or not 1 <= launch_count <= _MAX_NCU_LAUNCH_COUNT:
            raise ValueError(
                f"payload.launch_count must be an int 1..{_MAX_NCU_LAUNCH_COUNT}")
        # a section set at the 60 s default would be reaped like a hung kernel
        timeout_s = payload.get(
            "timeout_s", _SET_TIMEOUT_S if heavy else _DEFAULT_TIMEOUT_S)
        if isinstance(timeout_s, bool) \
                or not isinstance(timeout_s, (int, float)) \
                or not 1.0 <= float(timeout_s) <= _MAX_NCU_TIMEOUT_S:
            raise ValueError(
                "payload.timeout_s must be a number in "
                f"[1, {_MAX_NCU_TIMEOUT_S}] seconds (it must cover NCU's "
                "replay passes, not just one bare launch)")
        smem = _check_smem(payload.get("smem", 0), label="payload.smem")

        # make_plan checks dims and buffer names and C-wraps bare scalars
        buffers, seeds = _parse_buffers(payload)
        buffer_bytes = {b.name: 4 * b.dwords for b in buffers}
        index = {b.name: i for i, b in enumerate(buffers)}
        param_image = check_param_rows(args, buffer_bytes, label="args")
        check_tma_rows(args, len(buffers), label="args")
        args = plan_rows(args, index)
        for i, s in enumerate(setup):
            check_param_rows(s["args"], buffer_bytes,
                             label=f"setup[{i}].args")
            check_tma_rows(s["args"], len(buffers),
                           label=f"setup[{i}].args")
            s["args"] = plan_rows(s["args"], index)
        # after the payload's own checks, so a refused payload measures nothing
        t_map = time.monotonic()
        measured_maps = _maps_measured_here(payload, buffers, seeds)
        if measured_maps:
            timings["sm_side_s"] = round(time.monotonic() - t_map, 4)
        spec = make_plan(kernel=func_name,
                         grid=payload.get("grid", 1),
                         block=payload.get("block", 256),
                         smem=smem, buffers=buffers, args=args,
                         setup=setup)
        if cooperative:
            spec["plan"]["steps"][-1]["cooperative"] = True     # make_plan's profiled step

        from kerneltools.launch_limits import resolve_gpu_count
        gpu_count = resolve_gpu_count(payload)
        if "multi_gpu" in payload:
            spec["plan"]["multi_gpu"] = payload["multi_gpu"]
        if gpu_count != 1 or "gpu_count" in payload:
            spec["plan"]["gpu_count"] = gpu_count
        _arch_precheck([cubin])

        from . import ncu_capture  # late attr lookup: the test seam

        def capture(control):
            return ncu_capture.profile_cubin_ncu(
                cubin, spec, metrics=metrics, kernel_regex=func_name,
                launch_count=launch_count, clock_control=control,
                cache_control=cache_control, replay_mode=replay_mode,
                timeout_s=float(timeout_s),
                ncu_set=ncu_set, sections=sections,
                report_wait_s=(_SET_REPORT_WAIT_S if heavy
                               else _DEFAULT_REPORT_WAIT_S),
                metric_instances=metric_instances,
                **({"smem_carveout": carveout} if carveout is not None else {}),
                **report_opts)

        # A host that refuses to lock the clocks fails every "base" profile. One that did not ask
        # for "base" runs with clocks free instead, and says so in report.clock and the header; an
        # explicit "base" never does, because its numbers are wanted in the base frame or not at all.
        explicit_clock = "clock_control" in payload
        fallback = None
        # Clocks the host's admin fixed stay as they are: ncu's base or boost lock would move them
        # for every user of this GPU while it profiles, and nothing promises its unlock puts the
        # admin's values back (docs/FIXED_CLOCKS.md). A named frame other than 'none' refuses.
        fixed = _host_clock_lock()
        if fixed is not None and clock_control != "none":
            if explicit_clock:
                raise ValueError(_CLOCK_FIXED_EXPLICIT.format(
                    clock_control, fixed_words(fixed.get("declared") or fixed), clock_control))
            clock_control = "none"
        # remembered by this process, or by the router, whose memory outlives a single-use container
        # (mcp/tools/profile.py _mark_clock_refused_earlier)
        if clock_control == "base" and not explicit_clock \
                and (payload.get("clock_lock_refused_earlier") is True
                     or ncu_capture.clock_lock_recently_refused()):
            clock_control, fallback = "none", _CLOCK_REFUSED_EARLIER
        t_prof = time.monotonic()
        cap = capture(clock_control)
        refused_now = False
        if not cap.ok and clock_control != "none" \
                and getattr(cap, "clock_lock_refused", False):
            refused_now = True
            ncu_capture.note_clock_lock_refused()
            if not explicit_clock:
                timings["clock_lock_refused_s"] = round(time.monotonic() - t_prof, 4)
                clock_control, fallback = "none", _CLOCK_REFUSED
                cap = capture(clock_control)
        timings["profile_s"] = round(time.monotonic() - t_prof, 4)

        error = _annotate_ctrperm(cap.error)
        if error and explicit_clock and clock_control != "none" \
                and getattr(cap, "clock_lock_refused", False):
            error += _CLOCK_REFUSED_EXPLICIT.format(clock_control)
        # echo what actually ran, not merely what was requested
        report: dict[str, Any] = {
            "killed": bool(cap.killed),
            "profile": mode,
            "set": ncu_set,
            "sections": sections,
            "return_report": report_opts["return_report"],
            # a worker that ignored the sink would return nothing, silently
            "sink": report_opts["report_sink"],
            # as applied on the argv: the MCP layer refuses a worker that
            # ignored cache_control
            "cache_control": cache_control,
            "l2_start": NCU_L2_START_OF[cache_control],
            "replay_mode": replay_mode,
        }
        if getattr(cap, "cooperative_launches", 0):
            report["cooperative"] = True
        if carveout is not None:
            # CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT as set, and the launches that
            # carried it (setup launches included); the split the launch got is NCU's
            # launch__shared_mem_config_size
            report["smem_carveout"] = {"value": carveout,
                                       "launches": getattr(cap, "smem_carveout_launches", 0)}
        if param_image is not None:
            # the packed image, to hold against the captured buffer's size
            report["param_image"] = param_image
        tma_maps = tma_bindings(spec["plan"]["steps"])
        if tma_maps:
            # the buffer and byte each map is bound to; the caller fails a mismatch
            report["tma_desc_maps"] = tma_maps
        if error:
            report["error"] = error
        if isinstance(cap.report, dict):
            # Allowlist the merge: cap.report is artifact data, and it must not
            # rewrite `sink`, which the MCP server reads to decide on the filesystem.
            extra = {k: v for k, v in cap.report.items()
                     if k in _REPORT_ARTIFACT_KEYS}
            # a report-read failure must not overwrite the profile's error
            # (it would hide the ERR_NVGPUCTRPERM hint)
            read_err = cap.report.get("error")
            if read_err:
                extra["report_error"] = read_err
            report.update(extra)
        # always: a caller who never set clock_control does not know NCU pinned it to base
        report["clock"] = derive_clock(cap.metrics, clock_control,
                                       measure_clock=measure_clock)
        if fixed is not None:
            # the frame is the admin's declaration, which ncu left alone; a pre-profile read that
            # disagreed is said, never a reason to call the frame free (measure_clock has the GHz)
            ranges = fixed if fixed.get("state") == "locked" else (fixed.get("declared") or {})
            report["clock"]["fixed"] = {k: ranges[k] for k in ("sm_mhz", "memory_mhz") if k in ranges}
            if fixed.get("state") != "locked":
                report["clock"]["held"] = False
                report["clock"]["held_why"] = (fixed.get("by") or ["NVML did not confirm them"])[0]
        if fallback:
            # attempted: this profile tried the lock and was refused, rather than skipping it
            report["clock"]["fallback"] = {"from": "base", "reason": fallback,
                                           "attempted": fallback == _CLOCK_REFUSED}
        if refused_now:
            # this item's locked attempt was refused, a named frame's included: the router learns
            # from it (mcp/tools/profile.py _learn_clock_refusals)
            report["clock"]["lock_refused"] = True
        # always echoed: a missing `setup` key means a worker that ignored the field
        if isinstance(cap.setup, dict):
            report["setup"] = dict(cap.setup)
        elif not setup:
            report["setup"] = {"steps": 0, "ok": True}
        else:
            # unknown, never a synthesized ok: the host gate refuses anything but True
            report["setup"] = {
                "steps": len(setup), "ok": None,
                "error": "the capture layer returned no setup attestation, "
                         "so it is not known whether the setup launches ran"}
        if report["setup"].get("ok") is False:
            # a setup failure is not a result about the measured kernel
            report["error_stage"] = "setup"
        result: dict[str, Any] = {
            "kind": "ncu_profile_result@1",
            "ok": bool(cap.ok),
            "kernel_name": cap.kernel_name,
            "clock_control": clock_control,
            "seeds": seeds,
            # maps measured here in place of another chip's (buffers[i].measured_on)
            **(measured_maps or {}),
            **({"kernels": cap.kernels} if cap.kernels is not None else {}),
            **({"mlop": cap.mlop} if cap.mlop is not None else {}),
            **({"page_side": cap.page_side}
               if getattr(cap, "page_side", None) is not None else {}),
            "metrics": dict(cap.metrics),
            # the Nsight Compute that took these numbers, as `ncu --version` printed it; null when
            # it would not say (or a capture seam predates the field)
            "ncu_version": getattr(cap, "ncu_version", None),
            # named, so a None never reads as a silent gap
            **({"absent_metrics": absent}
               if cap.ok and (absent := absent_metrics(metrics, cap.metrics))
               else {}),
            **({"stand_ins": stand_ins} if stand_ins else {}),
            # the frame every summary number was taken in
            "summary_header": summary_header(
                clock=report["clock"], cache_control=cache_control,
                replay_mode=replay_mode, profile=mode,
                launch_count=launch_count),
            "summary": summarize_metrics(cap.metrics),
            "report": report,
            **({"metric_instances": dict(cap.metric_instances or {}),
                "metric_instances_raw": dict(cap.metric_instances_raw or {})}
               if metric_instances else {}),
            "gpu": _provenance(),
            "timings": timings,
            "mode": "gpu_ncu_profile",
            "security": {
                "gpu_executes_user_python": False,
                "container": "single_use_restricted_modal_gpu",
            },
        }
        if setup:
            result["setup_funcs"] = [s["kernel"] for s in setup]
        ps_block = result.get("page_side")
        if (isinstance(ps_block, dict) and "refused" not in ps_block
                and ps_block.get("uuid") != (result["gpu"] or {}).get("uuid")):
            # the tables describe the chip they were measured on
            result["ok"] = False
            report["error"] = (
                f"page_side tables were measured on chip "
                f"{ps_block.get('uuid')} but the profile reports chip "
                f"{(result['gpu'] or {}).get('uuid')}")
        return result
    finally:
        timings["container_total_s"] = round(time.monotonic() - t0, 4)


def evaluate_ncu_payload_json(payload_json: str) -> str:
    from ._receipts import mark_tracked
    mark_tracked()
    if isinstance(payload_json, (str, bytes)) \
            and len(payload_json) > _MAX_NCU_PAYLOAD_BYTES:
        raise ValueError(
            f"ncu_profile payload too large: {len(payload_json)} bytes "
            f"(max {_MAX_NCU_PAYLOAD_BYTES})")
    try:
        payload = json.loads(payload_json)
        return json.dumps(evaluate_ncu_payload(payload))
    except Exception as exc:
        from ._worker_ipc import infra_error_fields
        return json.dumps({
            "kind": "ncu_profile_result@1",
            "ok": False,
            "error": _annotate_ctrperm(f"{type(exc).__name__}: {exc}"),
            "error_type": type(exc).__name__,
            "traceback": _scrubbed_tb_tail(traceback),
            "metrics": {},
            "summary": {},
            "mode": "gpu_ncu_profile_error",
            # a worker that never started (dev.WorkerStartError)
            **infra_error_fields(exc),
        })


def evaluate_ncu_payloads_json(payloads_json: list[str]) -> list[str]:
    from ._receipts import mark_tracked
    mark_tracked()
    if len(payloads_json) > _MAX_NCU_BATCH_ITEMS:
        return [json.dumps({
            "kind": "ncu_profile_result@1",
            "ok": False,
            "error": (
                f"ncu_profile batch too long: {len(payloads_json)} items "
                f"(max {_MAX_NCU_BATCH_ITEMS}; NCU replay is slow — split)"),
            "error_type": "ValueError",
            "metrics": {},
            "summary": {},
            "mode": "gpu_ncu_profile_rejected",
        })]
    # each finished profile notes item_done, as a run batch's items do
    done = _ItemProgress(len(payloads_json))
    for i, p in enumerate(payloads_json):
        done[i] = evaluate_ncu_payload_json(p)
    return [done[i] for i in range(len(payloads_json))]
