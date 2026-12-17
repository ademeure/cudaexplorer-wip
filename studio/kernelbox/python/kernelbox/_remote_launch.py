"""Launch descriptions for ``kbox run`` and the remote A/B: targets, args_spec
buffers and their seeds, KernelScope plans, and the run_cubin items built
from them."""
from __future__ import annotations

import copy
import ctypes
import json
import math
import os
import shutil
import sys
import tempfile

from rsi_core.wire import encode_bytes
# The staged refusal, URL redaction and element sizes live in run_echoes, beside the echo check
# that needs them; this module and its callers keep reading them here.
from kerneltools.run_echoes import ELEM_BYTES, RemoteRunError, redact
from kerneltools.power import CLOCK_GUARD_FRAC  # noqa: F401  (re-exported by remote_run)
from kernelbox.cubin_run import (
    cubin_kernel_names, make_plan, parse_buffers_args, parse_dims,
)


# Storage element -> the output dtype the worker allocates (KernelScope's
# mcp_seeds._ELEM_SPEC): unsigned and bf16 buffers use their signed twin.
ELEM_SPEC = {
    "f32": "float32", "f64": "float64", "i32": "int32", "u32": "int32",
    "i64": "int64", "u64": "int64", "f16": "float16", "bf16": "int16",
    "i16": "int16", "u16": "int16", "i8": "int8", "u8": "uint8",
}


# Scalar ctype -> (plan dtype, ctypes type). Values go through the ctype so
# they wrap and round exactly as KernelScope sends them.
SCALAR_WIRE = {
    "f32": ("float32", ctypes.c_float), "f64": ("float64", ctypes.c_double),
    "i32": ("int32", ctypes.c_int32), "u32": ("uint32", ctypes.c_uint32),
    "i64": ("int64", ctypes.c_int64), "u64": ("uint64", ctypes.c_uint64),
    "i16": ("int16", ctypes.c_int16), "u16": ("uint16", ctypes.c_uint16),
    "i8": ("int8", ctypes.c_int8), "u8": ("uint8", ctypes.c_uint8),
}


_BUFFER_KEYS = frozenset({"kind", "elem", "count", "init", "seed", "salt",
                          "value", "fill_params", "fast", "wrap", "read_back",
                          "fill_sha256", "fill_digest", "hidden"})


# KernelScope display and verdict metadata, no effect on the launch
_BUFFER_KEYS_INERT = frozenset({"tol", "shape", "ktime_compare",
                                "glimpse_only"})


# KernelScope keys this module cannot honour, and what to do instead
_BUFFER_KEYS_REFUSED = {
    "pack": "pack groups are KernelScope's (lineinfo-split, or the serve)",
    "place": "die-side placement runs through run_cubin's place; use KernelScope",
    "seed_bytes": "a JSON args_spec carries no bytes; use a fill recipe",
    "expected": "give the expected bytes with --expect KEY=FILE",
}


_TENSOR_MAP_KEYS = frozenset({"kind", "buffer", "tensor_map"})


# Patterns drawn from `seed`; a seed on any other pattern is refused, as
# KernelScope's validator does.
_SEEDED = ("randn", "randbytes", "rand", "perm", "randint")


_MAX_SEED = (1 << 31) - 1


_INDEX_SALTED = frozenset({"zero", "zeros", "lis", "seq", "linspace",
                           "constant", "bits", "offsets"})


_SALTLESS = frozenset({"zero", "zeros", "seq", "linspace", "const",
                       "constant", "bits", "ones", "offsets"})


# the worker's per-launch watchdog when an item sets none
WORKER_DEFAULT_EVAL_TIMEOUT_S = 0.75


DEFAULT_BENCHTIME_S = 0.1


# the item cap when the server advertises none
DEFAULT_MAX_BATCH_ITEMS = 64


# The measured safe inline readback per call over every item
# (KSCOPE_READBACK_TOTAL_BYTES); KBOX_READBACK_TOTAL_BYTES overrides it.
DEFAULT_READBACK_BUDGET_BYTES = 8 << 20


# The encoded size of a call that ships plan input data inline. The server
# takes far more, but Modal drops the GPU call's argument near 1.9 MiB
# (KernelScope's measured mcp_exec._MAX_ITEM_BYTES).
CALL_INLINE_CEILING_BYTES = 1900 * 1024


# "auto" chains launches so a sample spans ~200 us, dividing the 2.05 us
# event tick by the launch count.
DEFAULT_LAUNCHES = "auto"


# The L2 starts a chain keeps. Under full-clean/full-dirty only the first
# launch starts prepared (8 MB read: 6.94 us alone, 2.67 us chained), so those
# stay one launch per event pair.
CHAIN_KEEPS_L2 = ("warm", "none")


# CLOCK_GUARD_FRAC (imported above): arms whose sampled SM clocks differ by more than it are
# flagged; the one rule is kerneltools.power.clock_rule, which KernelScope's Compare and pair read


NULL_KERNEL_NAME = "kbox_null_floor"


NULL_KERNEL_SOURCE = ('extern "C" __global__ void kbox_null_floor(int *p) { }\n')


L2_MODES = ("memset_read", "read", "none", "memset")


PRIORITIES = ("background", "none")


def redact_tree(obj):
    """:func:`redact` over every string in ``obj``."""
    if isinstance(obj, str):
        return redact(obj) if "://" in obj else obj
    if isinstance(obj, dict):
        return {redact_tree(k): redact_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_tree(x) for x in obj]
    return obj


# ── the target: a cubin or a CUDA source ──────────────────────────────


def target_fields(data: bytes, *, kernel: str | None = None,
                  defines: dict | None = None, label: str = "target",
                  math: str | None = None):
    """``(item fields, kernel name)``: a cubin becomes ``cubins`` +
    ``func_names``; anything else is CUDA source for NVRTC, compiled with fast
    math unless ``math`` is "ieee" (the item's math key; absent: fast)."""
    data = bytes(data)
    if data[:4] == b"\x7fELF":
        names = cubin_kernel_names(data)
        if kernel is None:
            if names is None or len(names) != 1:
                raise RemoteRunError(
                    "target", f"{label}: pick the kernel with --kernel"
                    + (f" (the cubin holds {', '.join(sorted(names))})"
                       if names else " (its kernels cannot be read)"))
            kernel = next(iter(names))
        elif names is not None and kernel not in names:
            raise RemoteRunError(
                "target", f"{label}: kernel {kernel!r} is not in the cubin; "
                f"it holds {', '.join(sorted(names))}")
        if defines:
            raise RemoteRunError(
                "spec", "--define only applies to a .cu target: a cubin is "
                "not recompiled")
        if math is not None:
            raise RemoteRunError(
                "spec", "--no-fast-math only applies to a .cu target: a cubin "
                "is not recompiled")
        return ({"cubins": [encode_bytes(data)],
                 "func_names": [kernel]}, kernel)
    try:
        src = data.decode("utf-8")
    except UnicodeDecodeError:
        raise RemoteRunError(
            "target", f"{label} is neither a cubin (ELF) nor UTF-8 CUDA "
            "source") from None
    from ._inline_sass_prestep import _has_inline_sass
    if "__sass__(" in src or _has_inline_sass(src):
        # a __sass__ or __clk__ kernel is built by `lineinfo-split inline-sass`, never NVRTC
        # (a __clk__ source must not go to NVRTC)
        raise RemoteRunError(
            "target", f"{label} holds a __sass__ or __clk__ block, which NVRTC cannot "
            "build. Use a Linux studio to build it and pass the "
            "cubin it writes")
    directives = {ln.split()[0] for ln in src.splitlines() if ln.strip().startswith(".")}
    if {".version", ".target"} <= directives:
        raise RemoteRunError(
            "target", f"{label} is PTX, and the server compiles CUDA C++ "
            "(NVRTC): assemble it here (ptxas -arch=<the GPU's sm> -o k.cubin "
            "k.ptx) and pass the cubin")
    fields = {"kernel_source": src}
    if kernel is not None:
        fields["func_names"] = [kernel]
    if defines:
        fields["defines"] = dict(defines)
    if math is not None:
        fields["math"] = math
    return fields, kernel


def read_target(path: str, **kw):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise RemoteRunError("target", f"cannot read {path}: {e}") from None
    return target_fields(data, label=path, **kw)


def parse_defines(specs) -> dict:
    """``--define NAME[=VALUE]`` -> dict; a bare NAME is "1"."""
    out = {}
    for s in specs or ():
        name, eq, value = str(s).partition("=")
        if not name:
            raise RemoteRunError("spec", f"--define {s!r}: expected NAME[=VALUE]")
        out[name] = value if eq else "1"
    return out


# ── launch descriptions ───────────────────────────────────────────────


def fill_salt(pattern: str, entry: dict, index: int) -> int:
    """The recipe ``salt`` for the buffer at parameter ``index``, the twin of
    ``lineinfo_split.seed_policy.fill_salt``: a stated salt wins, index fills
    salt by index, and random fills only for seed 0 or 1, so equal larger
    seeds give equal buffers."""
    if "salt" in entry:
        salt = entry["salt"]
        if isinstance(salt, bool) or not isinstance(salt, int) \
                or not 0 <= salt <= _MAX_SEED:
            raise ValueError("salt must be an int 0..2147483647")
        if pattern in _SALTLESS:
            raise ValueError(f"'salt' has no meaning for pattern {pattern!r}")
        return int(salt)
    if pattern in _INDEX_SALTED:
        return index
    return index if int(entry.get("seed", 1)) in (0, 1) else 0


def _is_zero_fill(init: str, entry: dict) -> bool:
    """All-zero bits known from the recipe (a float -0.0 constant is not)."""
    if init in ("zero", "zeros"):
        return True
    v = entry.get("value", 0)
    return init == "constant" and not v and not (
        isinstance(v, float) and math.copysign(1.0, v) < 0)


def buffer_seed(entry: dict, pi: int) -> dict:
    """Buffer ``pi``'s wire seed, checked by the generator's own validators
    before any call."""
    from kerneltools import seed_patterns as sp
    label = f"args_spec[{pi}]"
    init = entry.get("init", "zero")
    elem, count = entry["elem"], entry["count"]
    if not isinstance(init, str) or init not in sp.PATTERNS:
        raise ValueError(f"{label}: init {init!r} is not a fill pattern "
                         f"(one of {sorted(sp.PATTERNS)})")
    if elem not in sp.ELEM_ONLY.get(init, (elem,)):
        raise ValueError(f"{label}: init {init!r} fills only "
                         f"{'/'.join(sp.ELEM_ONLY[init])} buffers, not {elem}")
    if "seed" in entry:
        seed = entry["seed"]
        if init not in _SEEDED + sp.QUANT_PATTERNS:
            raise ValueError(f"{label}: seed only changes a random fill "
                             f"({', '.join(_SEEDED)} or a quantized one), "
                             f"not {init!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) \
                or not 0 <= seed <= _MAX_SEED:
            raise ValueError(f"{label}: seed must be an int 0..{_MAX_SEED}")
    if init == "constant":
        v = entry.get("value")
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(v):
            raise ValueError(f"{label}: init 'constant' needs a finite "
                             "number 'value'")
    elif init == "bits":
        sp.bits_word(entry.get("value"), label)
    elif "value" in entry:
        raise ValueError(f"{label}: value only goes with init 'constant' "
                         "or 'bits'")
    fp = entry.get("fill_params")
    if fp is not None:
        keys = (sp.PERM_PARAM_KEYS if init == "perm" else
                sp.RANDINT_PARAM_KEYS if init == "randint" else
                sp.RANDN_PARAM_KEYS if init == "randn" else
                sp.OFFSETS_PARAM_KEYS if init == "offsets" else
                sp.QUANT_PARAM_KEYS if init in sp.QUANT_PATTERNS else ())
        if not keys:
            raise ValueError(f"{label}: fill_params only go with a quantized "
                             "fill, perm, randint, offsets or randn (std)")
        if not isinstance(fp, dict) or set(fp) - set(keys):
            raise ValueError(f"{label}: fill_params takes {list(keys)}")
    if init == "randn" and fp:
        sp.check_randn(elem, fp, label)
    if init == "offsets":
        sp.check_offsets(elem, count, fp, label)
    if init == "randint":
        # refused here: learning it on the worker would cost a GPU call
        sp.check_randint(elem, count, fp, label)
    fast_ok = tuple(sp.FAST_PATTERNS) + tuple(
        p for p in getattr(sp, "MIX_PATTERNS", ()) if p not in sp.FAST_PATTERNS)
    for key, allowed, check in (("fast", fast_ok, sp.check_fast),
                                ("wrap", sp.WRAP_PATTERNS, sp.wrap_period)):
        if entry.get(key) is not None:
            if init not in allowed:
                raise ValueError(f"{label}: {key!r} has no meaning for init "
                                 f"{init!r} (takes it: {list(allowed)})")
            check(init, entry[key], label)
    salt = fill_salt(init, entry, pi)
    from rsi_core import digest as _digest
    if _is_zero_fill(init, entry):
        # a recorded digest survives the zero shortcut only if it is the zeros' digest
        try:
            zd = _digest.row_digest(entry)
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from None
        if zd is not None:
            alg = _digest.parse(zd)[0]
            if alg not in _digest.available():
                raise ValueError(f"{label}: a zero fill records a {alg} digest "
                                 "this host cannot check "
                                 f"({_digest.unavailable_words(alg)})")
            nbytes = count * ELEM_BYTES[elem]
            if _digest.of_zeros(nbytes, alg) != zd:
                raise ValueError(f"{label}: a zero fill records digest "
                                 f"{zd[:23]}…, not the digest of {nbytes} "
                                 "zero bytes")
        return {"fill": "zeros"}
    recipe = {"pattern": init, "elem": elem, "count": count,
              "seed": int(entry.get("seed", 1)), "salt": salt}
    if init in ("constant", "bits"):
        recipe["value"] = entry.get("value", 0)
    for k, v in (fp or {}).items():
        recipe[k] = v                   # layout params ride FLAT (expand reads them)
    for k in sp.TUNING_KEYS:
        # fast=false is what an absent key means, so it stays off the wire
        if entry.get(k) is not None and not (k == "fast"
                                             and entry[k] is False):
            recipe[k] = entry[k]
    try:
        fill_digest = _digest.row_digest(entry)
    except ValueError as e:
        raise ValueError(f"{label}: {e}") from None
    if fill_digest:
        # the plan evaluator's digest; fit_seed_digests re-hashes one the
        # server does not check
        recipe.update(_digest.recipe_wire(fill_digest))
    sp.recipe_args(recipe, nbytes=count * ELEM_BYTES[elem], label=label)
    if init in sp.QUANT_PATTERNS:
        # a layout that does not fit the count is refused before the round trip
        sp.quant_params(init, count, salt=salt, params=fp, label=label)
    return recipe


def _bytes_file_seed(a: dict, label: str) -> tuple:
    """A plan input that ships bytes -> ``(inline seed, raw byte count)``.
    The file must be the whole buffer and match the plan's sha256."""
    unknown = set(a) - {"kind", "elem", "count", "init", "bytes_file",
                        "sha256", "read_back", "hidden"} - _BUFFER_KEYS_INERT
    if unknown:
        raise ValueError(f"{label}: unknown keys {sorted(unknown)}")
    elem, count, rb = a.get("elem"), a.get("count"), a.get("read_back")
    if elem not in ELEM_SPEC:
        raise ValueError(f"{label}: elem must be one of {sorted(ELEM_SPEC)}")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"{label}: count must be a positive int")
    if rb is not None and (isinstance(rb, bool) or not isinstance(rb, int)
                           or not 0 <= rb <= count):
        raise ValueError(f"{label}: read_back must be 0..count")
    try:
        with open(a["bytes_file"], "rb") as f:
            raw = f.read()
    except (OSError, TypeError) as e:
        raise ValueError(f"{label}: the plan's input bytes: {e}") from None
    need = count * ELEM_BYTES[elem]
    if len(raw) != need:
        raise ValueError(f"{label}: the plan's input bytes are {len(raw)} "
                         f"bytes, the buffer is {need} ({count} x {elem})")
    import hashlib
    if hashlib.sha256(raw).hexdigest() != str(a.get("sha256", "")).lower():
        raise ValueError(f"{label}: the plan's input bytes do not match "
                         "their sha256")
    return ({"data_b64": encode_bytes(raw, compressed=True),
             "encoding": "zlib+b64"}, len(raw))


def check_call_inline(launch: dict, items: list) -> None:
    """Refuse a call shipping plan input data whose encoded items pass
    :data:`CALL_INLINE_CEILING_BYTES`, or whose shipped blob would decode past
    the worker's per-blob cap: both would fail only after the GPU dispatch.
    A launch of fill recipes ships no input bytes and is not judged."""
    from kernelbox.one_off_run import _MAX_DECODED_BLOB_BYTES as blob_cap
    for o, m in zip(launch["outputs"], launch["meta"]):
        raw = m["count"] * ELEM_BYTES[m["elem"]]
        for key, what in (("seed", ""), ("expected", "expected ")):
            if raw > blob_cap and isinstance(
                    (o.get(key) or {}).get("data_b64"), str):
                raise RemoteRunError(
                    "plan", f"{what}{m['name']} ships {raw:,} bytes once "
                    f"decoded ({m['count']:,} x {m['elem']}, zero padding "
                    f"included), over the worker's {blob_cap:,}-byte blob "
                    "cap: the worker would refuse it after the GPU dispatch",
                    hint="run a smaller shape (a smaller n), or bind the "
                         "input to a fill recipe so no bytes ship; padding "
                         "past the data compresses but still decodes in full")
    if not any(m.get("inline_bytes") for m in launch["meta"]):
        return
    size = len(json.dumps({"items": items}, separators=(",", ":")))
    if size <= CALL_INLINE_CEILING_BYTES:
        return
    parts = []
    for o, m in zip(items[0].get("outputs") or [], launch["meta"]):
        for key, what in (("seed", ""), ("expected", "expected ")):
            b64 = (o.get(key) or {}).get("data_b64")
            if isinstance(b64, str):
                parts.append(f"{what}{m['name']} {len(b64):,}")
    cub = sum(len(c) for it in items for c in it.get("cubins") or []
              if isinstance(c, str))
    if cub:
        parts.append(f"cubins {cub:,}")
    raise RemoteRunError(
        "plan", f"the call ships {size:,} bytes encoded ({', '.join(parts)}"
        f"{'' if len(items) == 1 else f'; {len(items)} items'}), over the "
        f"{CALL_INLINE_CEILING_BYTES:,}-byte ceiling of one GPU call's "
        "argument (the hosted boundary's transport drops it near 1.9 MiB)",
        hint="stage each big buffer once with the KernelBox MCP tool "
             "stage_blob and send the run_cubin item with outputs[i].seed = "
             "{file: <staged path>, sha256} (kbox_help('stage_blob'), "
             "kbox_help('run_cubin.outputs')); or run a smaller shape, or bind the "
             "input to a fill recipe (kbox run then ships no bytes)")


def launch_from_args_spec(args_spec, *, grid, block, smem: int = 0,
                          ship_bytes: bool = False) -> dict:
    """The run_cubin@1 args_spec list -> a launch. ``ship_bytes`` (only
    ``kbox run --plan-file``) takes a ``bytes_file`` row as an inline seed.
    A plan's tensor maps arrive as ``tensor_map`` rows plus ``hidden``
    buffer rows, and go out as ``rsi_core.tensormap.wire`` ``tma_desc``
    rows, as KernelScope's dispatch sends them."""
    if not isinstance(args_spec, list) or not args_spec:
        raise RemoteRunError("spec", "the args_spec must be a non-empty JSON "
                             "list, one entry per kernel parameter")
    # every buffer row is one worker output, in row order; a tensor-map row
    # may name a later one
    out_of = {}
    for pi, a in enumerate(args_spec):
        if isinstance(a, dict) and a.get("kind") == "buffer":
            out_of[pi] = len(out_of)
    outputs, meta, params, maps = [], [], [], []
    for pi, a in enumerate(args_spec):
        label = f"args_spec[{pi}]"
        if not isinstance(a, dict):
            raise RemoteRunError("spec", f"{label} must be an object")
        kind = a.get("kind")
        try:
            if kind == "buffer" and "hidden" in a and a["hidden"] is not True:
                raise ValueError(f"{label}: hidden must be true (a [buffers] "
                                 "row) when given")
            if kind == "buffer":
                for key, why in _BUFFER_KEYS_REFUSED.items():
                    if key in a:
                        raise ValueError(f"{label}: {key!r} is not taken "
                                         f"here: {why}")
                if a.get("init") == "bytes" and "bytes_file" in a \
                        and ship_bytes:
                    seed, nraw = _bytes_file_seed(a, label)
                    if not a.get("hidden"):
                        params.append({"ptr": "output", "idx": len(outputs)})
                    outputs.append({"spec": f"{ELEM_SPEC[a['elem']]};n={a['count']}",
                                    "seed": seed})
                    meta.append({"name": f"arg{pi}", "param": pi,
                                 "elem": a["elem"], "count": a["count"],
                                 "read_back": a.get("read_back"),
                                 "seed_source": "inline", "inline_bytes": nraw})
                    continue
                if a.get("init") == "bytes":
                    raise ValueError(f"{label}: init 'bytes': "
                                     + _BUFFER_KEYS_REFUSED["seed_bytes"])
                unknown = set(a) - _BUFFER_KEYS - _BUFFER_KEYS_INERT
                if unknown:
                    raise ValueError(f"{label}: unknown keys {sorted(unknown)}")
                elem, count = a.get("elem"), a.get("count")
                if elem not in ELEM_SPEC:
                    raise ValueError(f"{label}: elem must be one of "
                                     f"{sorted(ELEM_SPEC)}")
                if isinstance(count, bool) or not isinstance(count, int) \
                        or count < 1:
                    raise ValueError(f"{label}: count must be a positive int")
                rb = a.get("read_back")
                if rb is not None and (isinstance(rb, bool)
                                       or not isinstance(rb, int)
                                       or not 0 <= rb <= count):
                    raise ValueError(f"{label}: read_back must be 0..count")
                seed = buffer_seed(a, pi)
                if not a.get("hidden"):
                    params.append({"ptr": "output", "idx": len(outputs)})
                outputs.append({"spec": f"{ELEM_SPEC[elem]};n={count}",
                                "seed": seed})
                meta.append({"name": f"arg{pi}", "param": pi, "elem": elem,
                             "count": count, "read_back": rb,
                             "seed_source": ("zeros" if "fill" in seed
                                             else "pattern")})
            elif kind == "scalar":
                unknown = set(a) - {"kind", "ctype", "value", "gpu_id", "num_gpu"}
                if unknown:
                    raise ValueError(f"{label}: unknown keys {sorted(unknown)}")
                ctype, v = a.get("ctype"), a.get("value")
                if ctype not in SCALAR_WIRE:
                    raise ValueError(f"{label}: ctype must be one of "
                                     f"{sorted(SCALAR_WIRE)}")
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"{label}: value must be a number")
                wire, ct = SCALAR_WIRE[ctype]
                cast = float if ctype in ("f32", "f64") else int
                if a.get("gpu_id") or a.get("num_gpu"):
                    if a["ctype"] not in ("i32", "u32", "i64", "u64"):
                        raise ValueError(f"{label}: gpu_id requires an integer scalar")
                    params.append({"gpu_id" if a.get("gpu_id") else "num_gpu": wire})
                else:
                    params.append({"scalar": wire, "value": ct(cast(v)).value})
            elif kind == "tensor_map":
                params.append(_tma_param(a, label, args_spec, out_of))
                maps.append(a["buffer"])
            else:
                raise ValueError(f"{label}: kind must be 'buffer', 'scalar' "
                                 "or 'tensor_map'")
        except ValueError as e:
            raise RemoteRunError("spec", str(e)) from None
    unread = [pi for pi, a in enumerate(args_spec)
              if a.get("kind") == "buffer" and a.get("hidden") and pi not in maps]
    if unread:
        raise RemoteRunError(
            "spec", f"args_spec{unread}: a [buffers] row no tensor map reads "
            "(it has no kernel parameter, so nothing would reach it)")
    if maps and len(params) > _MAX_KERNEL_PARAMS:
        raise RemoteRunError(
            "spec", f"{len(params)} kernel parameters with a CUtensorMap: a "
            "tensor map launches through kernelParams, which takes at most "
            f"{_MAX_KERNEL_PARAMS} (WORKER_MAX_KERNEL_PARAMS)")
    if not outputs:
        raise RemoteRunError("spec", "the args_spec declares no buffer: a "
                             "kernel with no output has nothing to compare")
    return _launch(params, outputs, meta, grid=grid, block=block, smem=smem)


_MAX_KERNEL_PARAMS = 64


def _tensormap():
    try:
        from rsi_core import tensormap
    except ImportError as e:
        raise ValueError(f"a CUtensorMap row needs rsi_core.tensormap ({e}): "
                         "export PYTHONPATH=<checkout>/core:$PYTHONPATH") from None
    return tensormap


def _tma_param(a: dict, label: str, args_spec: list, out_of: dict) -> dict:
    """A bound CUtensorMap row -> its ``tma_desc`` parameter, after its
    encode rules and reach into the buffer are checked."""
    tm_mod = _tensormap()
    unknown = set(a) - _TENSOR_MAP_KEYS
    if unknown:
        raise ValueError(f"{label}: unknown keys {sorted(unknown)} (a tensor-map "
                         f"row takes {sorted(_TENSOR_MAP_KEYS)})")
    t = a.get("buffer")
    if isinstance(t, bool) or not isinstance(t, int) or t not in out_of:
        raise ValueError(f"{label}: buffer {t!r} is not a buffer row of this "
                         "args_spec (the row the map reads)")
    tm = a.get("tensor_map")
    if not isinstance(tm, dict) or set(tm) not in (
            set(tm_mod.CANON_KEYS), set(tm_mod.CANON_KEYS) - {"offset"}):
        raise ValueError(
            f"{label}: tensor_map is not a canonical map (keys "
            f"{sorted(tm_mod.CANON_KEYS)}, as lineinfo-split plan-args writes "
            "it): bind the parameter in a KernelScope plan's [args] and pass "
            "--plan-file")
    b = args_spec[t]
    if b.get("elem") not in ELEM_BYTES or isinstance(b.get("count"), bool) \
            or not isinstance(b.get("count"), int):
        raise ValueError(f"{label}: buffer row {t} has no elem and count")
    try:
        tm_mod.check(tm, int(b["count"]) * ELEM_BYTES[b["elem"]], label)
    except tm_mod.TensorMapError as e:
        raise ValueError(str(e)) from None
    return tm_mod.wire(tm, "output", out_of[t])


def tma_offset_maps(item: dict) -> int:
    """Maps at a nonzero offset: the count a ``run_cubin_tma_offset`` server
    echoes (an older worker encodes every map at the buffer's base)."""
    return sum(1 for st in ((item.get("plan") or {}).get("steps") or ())
               for p in st.get("params") or ()
               if isinstance(p, dict) and isinstance(p.get("tma_desc"), dict)
               and int(p["tma_desc"].get("offset") or 0))


def multi_gpu_echo_problem(item: dict, result: dict) -> str | None:
    """Why ``result`` does not confirm the GPU count ``item`` asked for, or None. An older
    server ignores gpu_count and multi_gpu and answers ok on one GPU, so the echo is the check
    (KernelScope's mcp_result applies the same rule)."""
    from kerneltools.launch_limits import MAX_GPUS, resolve_gpu_count
    plan = item.get("plan") if isinstance(item, dict) else None
    if not isinstance(plan, dict):
        return None
    try:
        count = resolve_gpu_count(plan)
    except ValueError:
        return None     # the server refuses an invalid request by name
    if count == 1:
        return None
    echo = result.get("multi_gpu")
    if count == "auto":
        if (not isinstance(echo, dict) or type(echo.get("count")) is not int
                or not 1 <= echo["count"] <= MAX_GPUS):
            return f"the worker did not report how many GPUs it used (it said {echo!r})"
        count = echo["count"]
    if echo != {"count": count, "stride_bytes": 1 << 40, "observed_device": 0}:
        return f"the worker did not confirm a {count}-GPU launch (it said {echo!r})"
    return None


def launch_from_buffers(buf_specs, args_str: str, *, grid, block,
                        smem: int = 0) -> dict:
    """``--buf NAME:DWORDS`` + ``--args A,B,64`` -> zeroed int32 buffers."""
    grid, block = _dims(grid, "--grid"), _dims(block, "--block")
    try:
        buffers, args = parse_buffers_args(buf_specs, args_str)
        if not buffers:
            raise ValueError("declare at least one --buf NAME:DWORDS (the "
                             "outputs are what gets compared)")
        spec = make_plan(kernel="k", grid=grid, block=block, smem=smem,
                         buffers=buffers, args=args)
    except (ValueError, TypeError) as e:
        raise RemoteRunError("spec", str(e)) from None
    outputs = [{"spec": f"int32;n={b['dwords']}", "seed": {"fill": "zeros"}}
               for b in spec["buffers"]]
    meta = [{"name": b["name"], "param": None, "elem": "i32",
             "count": b["dwords"], "read_back": None, "seed_source": "zeros"}
            for b in spec["buffers"]]
    return _launch(spec["plan"]["steps"][0]["params"], outputs, meta,
                   grid=grid, block=block, smem=smem)


def _dims(v, what: str) -> list:
    if isinstance(v, str):
        try:
            v = parse_dims(v)
        except ValueError:
            raise RemoteRunError("spec", f"{what} {v!r}: expected X[,Y[,Z]]") from None
    v = [v] if isinstance(v, int) else list(v)
    if not 1 <= len(v) <= 3 or any(isinstance(x, bool) or not isinstance(x, int)
                                   or x < 1 for x in v):
        raise RemoteRunError("spec", f"{what} must be 1-3 positive ints")
    return v + [1] * (3 - len(v))


def _launch(params, outputs, meta, *, grid, block, smem) -> dict:
    if isinstance(smem, bool) or not isinstance(smem, int) or smem < 0:
        raise RemoteRunError("spec", "--smem must be a non-negative int")
    step = {"kernel": 0, "grid": _dims(grid, "--grid"),
            "block": _dims(block, "--block"), "smem": smem,
            "params": params,
            # buffers are outputs the worker seeded: a clear would wipe them
            "clear_outputs": False}
    n = max(m["count"] for m in meta)
    return {"plan": {"steps": [step]}, "outputs": outputs, "meta": meta,
            # sizes are explicit here; the worker's legacy field is uint32
            "n": n if n <= 0xFFFFFFFF else 1}


def load_args_spec(text: str):
    src = text
    if text.startswith("@"):
        try:
            with open(text[1:], encoding="utf-8") as f:
                src = f.read()
        except OSError as e:
            raise RemoteRunError("spec", f"--args {text}: {e}") from None
    try:
        return json.loads(src)
    except ValueError as e:
        raise RemoteRunError("spec", f"--args {text[:40]}: not JSON ({e})") from None


def is_args_spec(args_str: str) -> bool:
    """True for ``@file`` or a JSON list rather than cubin_run's comma list."""
    s = (args_str or "").lstrip()
    return s.startswith("@") or s.startswith("[")


def launch_from_cli(buf_specs, args_str: str, *, grid, block,
                    smem: int = 0) -> dict:
    """Either spelling: an args_spec, or ``--buf`` + a comma ``--args``."""
    if is_args_spec(args_str):
        if buf_specs:
            raise RemoteRunError("spec", "--buf goes with a comma --args; an "
                                 "args_spec declares its buffers itself")
        return launch_from_args_spec(load_args_spec(args_str.strip()),
                                     grid=grid, block=block, smem=smem)
    return launch_from_buffers(buf_specs, args_str or "", grid=grid,
                               block=block, smem=smem)


def output_returns(launch: dict, *, head: int = 0) -> None:
    """Every output returns its full sha256, plus ``head`` elements (or its
    ``read_back``) inline."""
    for o, m in zip(launch["outputs"], launch["meta"]):
        n = m["read_back"] if m.get("read_back") is not None else head
        n = min(int(n), m["count"])
        o["return"] = ({"mode": "inline", "max_bytes": n * ELEM_BYTES[m["elem"]]}
                       if n > 0 else {"mode": "none"})


def attach_expected(launch: dict, expects, *, atol: float, rtol: float,
                    tolerances: dict | None = None) -> None:
    """``--expect KEY=FILE`` -> ``outputs[i].expected``. KEY is a --buf name,
    a parameter index (``2``/``arg2``) or a plan's parameter name; FILE is
    raw bytes or a ``.npy`` of the buffer's size. ``tolerances`` gives a key
    its own ``(atol, rtol)``."""
    base = (atol, rtol)
    for spec in expects or ():
        key, eq, path = str(spec).partition("=")
        if not eq or not key or not path:
            raise RemoteRunError("spec", f"--expect {spec!r}: expected KEY=FILE")
        k_atol, k_rtol = (tolerances or {}).get(key, base)
        hits = [i for i, m in enumerate(launch["meta"])
                if key in (m["name"], str(m["param"]), f"arg{m['param']}")]
        if len(hits) != 1:
            raise RemoteRunError(
                "spec", f"--expect {key}: no single output by that name; the "
                "outputs are " + ", ".join(m["name"] for m in launch["meta"]))
        m = launch["meta"][hits[0]]
        atol, rtol = k_atol, k_rtol
        if m["elem"] == "bf16" and atol + rtol * 32768 >= 1:
            # The worker compares a bf16 buffer's int16 BITS, so rtol 1e-2
            # would pass 1.5 for 1.0; only a tolerance no bit difference
            # passes is honest.
            raise RemoteRunError(
                "spec", f"--expect {key}: a bf16 output is compared on the "
                "worker as its int16 bits, so --atol/--rtol would bound the "
                "bit patterns, not the values; use --atol 0 --rtol 0 (bit-exact), "
                "or read the output back and compare in numpy (kbox_orient())")
        raw = _read_expected(path)
        need = m["count"] * ELEM_BYTES[m["elem"]]
        if len(raw) != need:
            raise RemoteRunError(
                "spec", f"--expect {key}: {path} holds {len(raw)} bytes, the "
                f"buffer is {need} ({m['count']} x {m['elem']}); the worker "
                "compares whole buffers")
        launch["outputs"][hits[0]]["expected"] = {
            "data_b64": encode_bytes(raw, compressed=True),
            "encoding": "zlib+b64", "atol": float(atol), "rtol": float(rtol)}
        m["expected"] = path


def _read_expected(path: str) -> bytes:
    if path.endswith(".npy"):
        try:
            import numpy as np
            return np.ascontiguousarray(np.load(path, allow_pickle=False)).tobytes()
        except (OSError, ValueError) as e:
            raise RemoteRunError("spec", f"--expect {path}: {e}") from None
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise RemoteRunError("spec", f"--expect {path}: {e}") from None


# ── a KernelScope TOML launch plan (--plan-file) ──────────────────────


def plan_launch(a, target: str | None, *, arch: str | None = None,
                expected: bool = False, cooperative_ok: bool = True,
                served=None, gpu_flag: str = "--gpu-type") -> dict | None:
    """``--plan-file`` -> the launch ``lineinfo-split plan-args`` resolves, or
    None without a plan. Flags outrank the plan; ``--args``/``--buf`` beside a
    plan are refused. A symbolic grid resolves from ``--gpu-type``, else
    ``arch`` (and ``served``, plan_args.resolve's, when the arch's GPUs differ in SM count).
    Returns ``{grid, block, smem, cooperative, args_spec, names, expected, expected_dir, notes,
    shape, doc}``."""
    from kernelbox import plan_args as pa
    plan = getattr(a, "plan_file", None)
    if not plan:
        for flag, attr in (("--shape", "shape"), ("--source", "source")):
            if getattr(a, attr, None):
                raise RemoteRunError("spec", f"{flag} goes with --plan-file "
                                     "(a TOML launch plan)")
        return None
    if getattr(a, "args", "") or getattr(a, "buf", None):
        raise RemoteRunError("spec", "--plan-file and --args/--buf are two "
                             "spellings of one launch: give one")
    cubin = None
    if target and os.path.isfile(target):
        with open(target, "rb") as f:
            head = f.read()
        if head[:4] == b"\x7fELF":
            cubin = target
            if arch is None:
                from kernelbox.phase_dither import cubin_sm
                sm = cubin_sm(head)
                arch = f"sm_{sm}" if sm else None
    exp_dir = tempfile.mkdtemp(prefix="kbox_plan_expected.") if expected else None
    try:
        sh, doc = pa.launch_for(a, target, cubin=cubin,
                                kernel=getattr(a, "kernel", None),
                                gpu_type=getattr(a, "gpu_type", None),
                                arch=arch, expected_dir=exp_dir,
                                worker_caps=True, served=served, gpu_flag=gpu_flag)
    except BaseException as e:
        if exp_dir:
            shutil.rmtree(exp_dir, ignore_errors=True)
        if isinstance(e, pa.GpuArchRefusal):
            raise RemoteRunError("gpu-arch", str(e), hint=e.hint) from None
        if isinstance(e, pa.PlanArgsError):
            raise RemoteRunError("plan", str(e)) from None
        raise
    coop = bool(getattr(a, "cooperative", False) or sh.get("cooperative"))
    if coop and not cooperative_ok:
        if exp_dir:
            shutil.rmtree(exp_dir, ignore_errors=True)
        raise RemoteRunError("plan", "the plan asks for a cooperative launch, "
                             "which this verb does not make")
    smem = getattr(a, "smem", None)
    return {"grid": a.grid if getattr(a, "grid", None) is not None else sh["grid"],
            "block": a.block if getattr(a, "block", None) is not None else sh["block"],
            "smem": int(smem) if smem is not None else int(sh["smem"]),
            "cooperative": coop, "gpu_count": sh.get("gpu_count", 1), "args_spec": sh["args_spec"],
            **({"multi_gpu": sh["multi_gpu"]} if "multi_gpu" in sh else {}),
            **({"exec": dict(sh["exec"])} if sh.get("exec") else {}),
            "names": [p["name"] for p in doc["params"]],
            "expected": sh.get("expected") or {}, "expected_dir": exp_dir,
            "notes": list(doc.get("notes") or []), "shape": sh.get("name"),
            "doc": doc, "symbol": doc.get("symbol"),
            "num_sms": (dict(sh["num_sms"], expr=sh.get("grid_expr"))
                        if sh.get("num_sms") and getattr(a, "grid", None) is None
                        else None)}


def launch_from_plan(pl: dict, *, ship_bytes: bool = False) -> dict:
    """The launch of a :func:`plan_launch` result, outputs named as the plan
    names the parameters."""
    launch = launch_from_args_spec(pl["args_spec"], grid=pl["grid"],
                                   block=pl["block"], smem=pl["smem"],
                                   ship_bytes=ship_bytes)
    if "multi_gpu" in pl:
        launch["plan"]["multi_gpu"] = pl["multi_gpu"]
    if "gpu_count" in pl:
        launch["plan"]["gpu_count"] = pl["gpu_count"]
    if pl.get("exec"):
        # the plan's [exec]: make_item asks for that locality domain's SMs, and a grid of num_sms
        # was sized here from a count the split must grant (exec_side_echo_problem)
        launch["exec"] = dict(pl["exec"])
        if (pl.get("num_sms") or {}).get("num_sms"):
            launch["exec_host_sm_count"] = int(pl["num_sms"]["num_sms"])
    for m in launch["meta"]:
        if m.get("param") is not None and m["param"] < len(pl["names"]):
            m["name"] = pl["names"][m["param"]]
    return launch


def attach_plan_expected(launch: dict, pl: dict, explicit=(), *,
                         atol=None, rtol=None) -> None:
    """The plan's ``[expected]`` onto ``launch``; an explicit ``--expect`` and
    given tolerances win. Removes the plan's expected files after."""
    try:
        taken = {str(e).partition("=")[0] for e in explicit or ()}
        names = pl["names"]
        todo, tols = [], {}
        for pi, e in sorted(pl["expected"].items(), key=lambda kv: int(kv[0])):
            nm = names[int(pi)]
            if {pi, nm, f"arg{pi}"} & taken:
                continue
            at = float(e["atol"]) if atol is None else float(atol)
            rt = float(e["rtol"]) if rtol is None else float(rtol)
            m = next((m for m in launch["meta"] if str(m.get("param")) == str(pi)), {})
            if m.get("elem") == "bf16" and (at or rt):
                # a bf16 output is compared as int16 bits: only exact means anything
                raise RemoteRunError(
                    "plan", f"the plan's [expected] {nm}: a bf16 output is "
                    "compared on the worker as its bits, so its tolerance must "
                    f"be atol = 0, rtol = 0 (the plan gives {at:g}, {rt:g})",
                    hint="set tol = { " + nm + " = { atol = 0, rtol = 0 } } in "
                         "the plan, or judge it through lineinfo-split or a serve")
            todo.append(f"{pi}={e['file']}")
            tols[str(pi)] = (at, rt)
        try:
            attach_expected(launch, todo, atol=1e-5, rtol=1e-5, tolerances=tols)
        except RemoteRunError as err:
            raise RemoteRunError(
                "plan", f"the plan's [expected]: {err}",
                hint="a bf16 output is compared on the worker as bits: give it "
                     "atol = 0, rtol = 0 in the plan's tol, or judge it through "
                     "lineinfo-split or a serve") from None
    finally:
        if pl.get("expected_dir"):
            shutil.rmtree(pl["expected_dir"], ignore_errors=True)


def print_plan_notes(pl: dict | None) -> None:
    """The plan's notes on stderr, once each."""
    for n in dict.fromkeys((pl or {}).get("notes") or ()):
        print(f"plan: {n}", file=sys.stderr)
    sms = ((pl or {}).get("num_sms") or {})
    if sms.get("num_sms"):
        print(f"plan: grid {sms.get('expr')} sized for num_sms = "
              f"{sms['num_sms']} ({sms.get('from')}); the worker does not "
              "re-resolve it, so on another GPU pass --grid", file=sys.stderr)


def profile_item(cubin: bytes, kernel: str, args_spec: list, *, grid, block,
                 smem: int = 0, cooperative: bool = False) -> dict:
    """One ``profile_cubin`` item for an args_spec launch, seeded as
    ``kbox run`` seeds it. Check its result with ``ncu_run.cooperative_echo_gate``."""
    if any(isinstance(a, dict) and (a.get("kind") == "tensor_map" or a.get("hidden"))
           for a in args_spec):
        raise RemoteRunError(
            "spec", "a CUtensorMap parameter is not bound by kbox profile "
            "(ncu_profile@1 takes it as a tma_desc row, which this verb does "
            "not send): profile it through KernelScope (profile, or the "
            "profile MCP tool), which binds the plan's maps")
    launch = launch_from_args_spec(args_spec, grid=grid, block=block, smem=smem)
    step = launch["plan"]["steps"][0]
    buffers, args = [], []
    for pi, a in enumerate(args_spec):
        if a.get("kind") == "scalar":
            wire, ct = SCALAR_WIRE[a["ctype"]]
            cast = float if a["ctype"] in ("f32", "f64") else int
            args.append({"scalar": wire, "value": ct(cast(a["value"])).value})
            continue
        nbytes = int(a["count"]) * ELEM_BYTES[a["elem"]]
        if nbytes % 4:
            raise RemoteRunError("spec", f"args_spec[{pi}]: {nbytes} bytes is "
                                 "not whole dwords; profile_cubin buffers are "
                                 "dwords")
        name = f"a{pi}"
        b = {"name": name, "dwords": nbytes // 4}
        seed = buffer_seed(a, pi)
        if "fill" not in seed:
            b["seed"] = seed
        buffers.append(b)
        args.append(name)
    return {"cubins": [encode_bytes(bytes(cubin))],
            "func_names": [kernel], "grid": step["grid"],
            "block": step["block"], "smem": step["smem"],
            "buffers": buffers, "args": args, **({"cooperative": True} if cooperative else {})}


def make_item(fields: dict, launch: dict, *, eval_timeout_s=None,
              benchmark=None, cooperative: bool = False, repeat=None) -> dict:
    """One run_cubin item with deep copies of the launch, so items built from
    one launch share seeds and nothing edited later leaks between them."""
    item = dict(fields)
    item["plan"] = copy.deepcopy(launch["plan"])
    item["outputs"] = copy.deepcopy(launch["outputs"])
    item["n"] = launch["n"]
    if eval_timeout_s is not None:
        item["eval_timeout_s"] = float(eval_timeout_s)
    if benchmark is not None:
        item["benchmark"] = dict(benchmark)
    if cooperative:
        item["cooperative"] = True
    if repeat is not None:
        item["repeat"] = copy.deepcopy(repeat)
    item.update(exec_fields(launch))
    return item


def exec_fields(launch: dict) -> dict:
    """The item keys that pin a run to the plan's ``[exec]`` SMs, or {}: every item of one
    measurement (both arms, the null floor) must run on the same SMs."""
    ex = launch.get("exec")
    if not ex:
        return {}
    return {"exec_side": ex["side"], **({"exec_supplemental": True} if ex.get("supplemental") else {}),
            **{f"exec_{k}": ex[k] for k in ("sm_count", "coschedule") if ex.get(k)}}


def exec_host_kw(launch: dict) -> dict:
    """``run_batch``'s keyword for the count a grid of num_sms was sized from under the plan's
    [exec], or {} (no [exec], or a literal grid)."""
    n = launch.get("exec_host_sm_count")
    return {"host_sm_count": n} if n else {}


def exec_side_echo_problem(item: dict, result: dict, host_sm_count=None) -> str | None:
    """Why ``result`` does not confirm the SMs ``item`` asked for, or None. An older server
    ignores exec_side and answers ok on every SM, so the echo is the check (KernelScope's
    mcp_result.check_exec_echo applies the same rule). An asked ``exec_sm_count`` and
    ``exec_coschedule`` must come back as ``sm_count_asked`` and ``coschedule``, and the granted
    count must be the asked one and ``host_sm_count``, the count a grid of num_sms was sized from
    on the host (launch_from_plan's ``exec_host_sm_count``)."""
    side = item.get("exec_side") if isinstance(item, dict) else None
    if side is None:
        return None
    echo = result.get("exec_side")
    want = (side, bool(item.get("exec_supplemental")), item.get("exec_sm_count"),
            item.get("exec_coschedule"))
    if not isinstance(echo, dict) or (echo.get("domain"), bool(echo.get("supplemental")),
                                      echo.get("sm_count_asked"), echo.get("coschedule")) != want:
        return (f"the worker did not confirm it ran on locality domain {side}"
                f"{' with its supplemental SMs' if want[1] else ''}"
                f"{f', {want[2]} SMs asked' if want[2] else ''}"
                f"{f', coschedule {want[3]}' if want[3] else ''} (it said {echo!r})")
    n = echo.get("sm_count")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return f"the worker's exec_side echo names no SM count ({n!r}); refusing an unknown state"
    for what, want_n in (("exec_sm_count asked for", want[2]),
                         ("the host sized num_sms as", host_sm_count)):
        if want_n and n != want_n:
            return (f"the worker's split granted {n} SMs, and {what} {want_n}; set the plan's "
                    f"[exec] sm_count = {n} (exec_sm_count_mismatch)")
    return None
