"""The launch record (``lineinfo-split/import-launch@1``): its one validator.

One captured launch of an imported kernel: the whole parameter buffer as the driver received
it, grid, block, dynamic shared memory, attributes, and a pointer map naming the 8-byte words
that held device addresses and their allocations. KernelScope replays it byte for byte,
re-pointing only those words (docs/IMPORT_BINARY.md §8.1-§8.3). The capture checks every record
before shipping (:mod:`kscope_capture.launch`); the serve checks every record it stores (§8.4).
Standard library only; refusals are :class:`LaunchError` with a stable ``code``
(``launch_cubin_mismatch``, ``unknown_kernel`` and ``param_layout_mismatch`` need the cubin).
"""
from __future__ import annotations

import base64
import binascii
import datetime
import hashlib
import json
import re
from typing import Any, Mapping

from .bundle import BundleError

SCHEMA = "lineinfo-split/import-launch@1"

# caps (§8.2, §8.3); the parameter buffer limit is CUDA's on Volta and later
MAX_PARAM_BYTES = 32764
#: shipped content (integer and bool buffers only), per buffer and in all
MAX_CONTENT_BYTES = 256 << 10
MAX_CONTENT_TOTAL = 1 << 20
#: buffers a record may name (the group GEMM has 40 allocations)
MAX_BUFFERS = 256
MAX_TABLE_FIRST = 16
#: the largest buffer a record may describe (geometry, not bytes)
MAX_BUFFER_BYTES = 1 << 44
MAX_RECORD_BYTES = 1 << 20

#: cuLaunchKernel's ranges; smem_dynamic up to the largest shipping opt-in (227 KiB)
GRID_MAX = (2**31 - 1, 65535, 65535)
BLOCK_MAX = (1024, 1024, 64)
BLOCK_THREADS_MAX = 1024
SMEM_DYNAMIC_MAX = 227 << 10
CLUSTER_CTAS_MAX = 16

VIAS = ("cupti", "stream_capture")
APIS = ("cuLaunchKernel", "cuLaunchKernel_ptsz", "cuLaunchKernelEx",
        "cuLaunchKernelEx_ptsz", "cuLaunchCooperativeKernel",
        "cuLaunchCooperativeKernel_ptsz", "graph_kernel_node")
ROLES = ("read", "written", "unknown")
SOURCES = ("arg", "allocator", "driver")
PATCH_KINDS = ("ptr", "tensor_map")
#: dtypes whose pre-call bytes may ship as content (§8.2: index, offset, count arrays)
CONTENT_DTYPES = ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
                  "int64", "uint64")
#: byte dtypes the recorder never copies: their bytes may be packed weights or another tensor's
#: data viewed as bytes, so such a buffer is named in the record with ``not_recorded`` instead
BYTE_DTYPES = ("int8", "uint8")

#: the attribute vocabulary (§8.7): flags 0/1, dims [x, y, z], event-like ones recorded as 1 so
#: the plan can refuse them in words; anything else is ``bad_attr``
ATTR_FLAGS = ("cooperative", "programmatic_stream_serialization",
              "launch_completion_event", "programmatic_event",
              "device_updatable_kernel_node", "nvlink_util_centric_scheduling")
ATTR_DIMS = ("cluster_dim", "preferred_cluster_dim")
ATTR_INTS = ("cluster_scheduling_policy", "priority", "mem_sync_domain",
             "preferred_smem_carveout", "portable_cluster_size_mode")
ATTR_OTHER = ("mem_sync_domain_map", "access_policy_window")
ATTRS = ATTR_FLAGS + ATTR_DIMS + ATTR_INTS + ATTR_OTHER

_TOP_REQUIRED = {"schema", "subject", "cubin_sha256", "symbol", "captured", "grid",
                 "block", "smem_dynamic", "params", "param_bytes", "buffers", "patches",
                 "unresolved", "pointer_tables"}
_TOP_OPTIONAL = {"attrs", "scalars"}
_CAPTURED_REQUIRED = {"at", "via", "api", "sm"}
_CAPTURED_OPTIONAL = {"host", "gpu", "driver", "call"}
_PARAM_KEYS = {"offset", "bytes"}
_BUFFER_REQUIRED = {"name", "bytes", "align", "source", "role"}
_BUFFER_OPTIONAL = {"arg", "dtype", "shape", "content", "not_recorded"}
_CONTENT_KEYS = {"path", "sha256"}
_PATCH_KEYS = {"at", "buffer", "offset", "kind", "align"}
_UNRESOLVED_KEYS = {"at", "value", "why"}
_TABLE_KEYS = {"buffer", "hits", "first"}
_SCALAR_KEYS = {"at", "bytes", "type", "value"}
_APW_KEYS = {"base", "num_bytes", "hit_ratio", "hit_prop", "miss_prop"}

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_SUBJECT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,159}$")
_SYMBOL_RE = re.compile(r"^[A-Za-z_$.][A-Za-z0-9_$.]{0,4095}$")
_SM_RE = re.compile(r"^sm_[0-9]{2,3}[af]?$")
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_DTYPE_RE = re.compile(r"^[A-Za-z0-9_]{1,40}$")
_CONTENT_PATH_RE = re.compile(r"^launch/[0-9]{1,4}\.bin$")
_HEX_RE = re.compile(r"^0x[0-9a-f]{1,16}$")
_AT_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?Z$")
_TEXT_MAX = 256


class LaunchError(BundleError):
    """A launch record KernelScope refuses. ``code`` is stable."""


def _err(code: str, msg: str) -> LaunchError:
    return LaunchError(code, msg)


def _keys(where: str, obj: Any, required: set, optional: set = frozenset()) -> None:
    if not isinstance(obj, dict):
        raise _err("bad_type", f"{where} must be an object")
    unknown = sorted(set(obj) - required - set(optional))
    if unknown:
        raise _err("unknown_key", f"{where} has unknown key(s) {unknown}")
    missing = sorted(required - set(obj))
    if missing:
        raise _err("missing_key", f"{where} lacks required key(s) {missing}")


def _int(where: str, v: Any, lo: int, hi: int, code: str = "bad_type") -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise _err(code, f"{where} must be an integer in [{lo}, {hi}], not {v!r}")
    return v


def _text(where: str, v: Any, code: str = "bad_type", cap: int = _TEXT_MAX) -> str:
    if not isinstance(v, str) or not v or len(v) > cap or any(
            ord(c) < 32 or ord(c) == 127 for c in v):
        raise _err(code, f"{where} must be a printable string of 1 to {cap} characters")
    return v


def _list(where: str, v: Any, cap: int, code: str = "bad_type") -> list:
    if not isinstance(v, list):
        raise _err("bad_type", f"{where} must be a list")
    if len(v) > cap:
        raise _err(code, f"{where} has {len(v)} entries, more than {cap}")
    return v


def _dim3(where: str, v: Any, hi: tuple[int, int, int], code: str) -> list[int]:
    if not isinstance(v, list) or len(v) != 3:
        raise _err(code, f"{where} must be [x, y, z]")
    for i, (d, h) in enumerate(zip(v, hi)):
        _int(f"{where}[{i}]", d, 1, h, code)
    return v


def pow2_align(addr: int, cap: int = 256) -> int:
    """The largest power of two up to ``cap`` dividing ``addr`` (a patch keeps its alignment, §8.2)."""
    if addr <= 0:
        return 1
    a = addr & -addr
    return cap if a > cap else a


def _is_pow2(v: int) -> bool:
    return v > 0 and v & (v - 1) == 0


def b64decode(where: str, s: Any) -> bytes:
    """Strict standard base64 (padding required, no whitespace)."""
    if not isinstance(s, str):
        raise _err("bad_type", f"{where} must be a base64 string")
    try:
        raw = base64.b64decode(s.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError, ValueError):
        raise _err("bad_params", f"{where} is not canonical base64") from None
    if base64.b64encode(raw).decode("ascii") != s:
        raise _err("bad_params", f"{where} is not canonical base64")
    return raw


def _attrs(a: Any) -> None:
    if not isinstance(a, dict):
        raise _err("bad_type", "attrs must be an object")
    for name, v in a.items():
        w = f"attrs.{name}"
        if name not in ATTRS:
            raise _err("bad_attr", f"launch attribute {name!r} is not in "
                       f"import-launch@1's vocabulary {list(ATTRS)} (§8.7)")
        if name in ATTR_FLAGS:
            if name in ("cooperative", "programmatic_stream_serialization",
                        "nvlink_util_centric_scheduling"):
                _int(w, v, 0, 1, "bad_attr")
            else:
                _int(w, v, 1, 1, "bad_attr")
        elif name in ATTR_DIMS:
            _dim3(w, v, (CLUSTER_CTAS_MAX,) * 3, "bad_attr")
            if v[0] * v[1] * v[2] > CLUSTER_CTAS_MAX:
                raise _err("bad_attr", f"{w} {v} has more than {CLUSTER_CTAS_MAX} CTAs")
        elif name == "cluster_scheduling_policy":
            _int(w, v, 0, 2, "bad_attr")
        elif name == "portable_cluster_size_mode":
            _int(w, v, 0, 2, "bad_attr")
        elif name == "mem_sync_domain":
            _int(w, v, 0, 1, "bad_attr")
        elif name == "priority":
            _int(w, v, -(2**31), 2**31 - 1, "bad_attr")
        elif name == "preferred_smem_carveout":
            _int(w, v, -1, 100, "bad_attr")
        elif name == "mem_sync_domain_map":
            if not isinstance(v, list) or len(v) != 2:
                raise _err("bad_attr", f"{w} must be [default, remote]")
            for i, d in enumerate(v):
                _int(f"{w}[{i}]", d, 0, 255, "bad_attr")
        elif name == "access_policy_window":
            if not isinstance(v, dict) or set(v) - _APW_KEYS:
                raise _err("bad_attr", f"{w} must be an object with keys from "
                           f"{sorted(_APW_KEYS)}")
            for k, x in v.items():
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise _err("bad_attr", f"{w}.{k} must be a number")


def _param_of(params: list[dict], at: int, size: int) -> dict | None:
    for p in params:
        if p["offset"] <= at and at + size <= p["offset"] + p["bytes"]:
            return p
    return None


def _word(blob: bytes, at: int) -> int:
    return int.from_bytes(blob[at:at + 8], "little")


def check_record(r: Any) -> dict:
    """Check a record's shape and internal consistency (no files, no cubin); returns it."""
    _keys("launch", r, _TOP_REQUIRED, _TOP_OPTIONAL)
    if r["schema"] != SCHEMA:
        raise _err("bad_schema", f"schema is {r['schema']!r}, expected {SCHEMA!r}")
    if not isinstance(r["subject"], str) or not _SUBJECT_RE.fullmatch(r["subject"]):
        raise _err("bad_subject", f"subject {r['subject']!r} must match {_SUBJECT_RE.pattern}")
    if not isinstance(r["cubin_sha256"], str) or not _SHA_RE.fullmatch(r["cubin_sha256"]):
        raise _err("bad_sha", "cubin_sha256 must be 64 lowercase hex digits")
    if not isinstance(r["symbol"], str) or not _SYMBOL_RE.fullmatch(r["symbol"]):
        raise _err("bad_symbol", f"symbol {str(r['symbol'])[:80]!r} is not a kernel symbol")

    c = r["captured"]
    _keys("captured", c, _CAPTURED_REQUIRED, _CAPTURED_OPTIONAL)
    if not isinstance(c["at"], str) or not _AT_RE.fullmatch(c["at"]):
        raise _err("bad_captured", "captured.at must be UTC ISO-8601, like "
                   "2026-09-26T19:28:00Z")
    try:
        datetime.datetime.strptime(c["at"][:19], "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        raise _err("bad_captured", f"captured.at {c['at']!r} is not a real time") from None
    if c["via"] not in VIAS:
        raise _err("bad_captured", f"captured.via {c['via']!r} is not one of {list(VIAS)}")
    if c["api"] not in APIS:
        raise _err("bad_captured", f"captured.api {c['api']!r} is not one of {list(APIS)}")
    if (c["via"] == "stream_capture") != (c["api"] == "graph_kernel_node"):
        raise _err("bad_captured", "captured.api is graph_kernel_node exactly when "
                   "captured.via is stream_capture")
    if not isinstance(c["sm"], str) or not _SM_RE.fullmatch(c["sm"]):
        raise _err("bad_captured", f"captured.sm {c['sm']!r} must look like sm_120a")
    for k in ("host", "gpu", "call"):
        if k in c:
            _text(f"captured.{k}", c[k], "bad_captured")
    if "driver" in c:
        _int("captured.driver", c["driver"], 1000, 10**6, "bad_captured")

    _dim3("grid", r["grid"], GRID_MAX, "bad_launch")
    _dim3("block", r["block"], BLOCK_MAX, "bad_launch")
    b = r["block"]
    if b[0] * b[1] * b[2] > BLOCK_THREADS_MAX:
        raise _err("bad_launch", f"block {b} has more than {BLOCK_THREADS_MAX} threads")
    _int("smem_dynamic", r["smem_dynamic"], 0, SMEM_DYNAMIC_MAX, "bad_launch")
    attrs = r.get("attrs", {})
    _attrs(attrs)
    if "cluster_dim" in attrs:
        cl = attrs["cluster_dim"]
        if any(g % d for g, d in zip(r["grid"], cl)):
            raise _err("bad_launch", f"grid {r['grid']} is not a multiple of the "
                       f"cluster {cl}")

    blob = b64decode("param_bytes", r["param_bytes"])
    params = _list("params", r["params"], MAX_PARAM_BYTES, "bad_params")
    end = 0
    for i, p in enumerate(params):
        _keys(f"params[{i}]", p, _PARAM_KEYS)
        _int(f"params[{i}].offset", p["offset"], 0, MAX_PARAM_BYTES, "bad_params")
        _int(f"params[{i}].bytes", p["bytes"], 1, MAX_PARAM_BYTES, "bad_params")
        if p["offset"] < end:
            raise _err("bad_params", f"params[{i}] at {p['offset']} overlaps or is out of "
                       "order: params are the kernel's KPARAM_INFO, sorted")
        end = p["offset"] + p["bytes"]
    if end > MAX_PARAM_BYTES:
        raise _err("bad_params", f"the parameters take {end} bytes > {MAX_PARAM_BYTES}")
    if len(blob) != end:
        raise _err("bad_params", f"param_bytes holds {len(blob)} bytes; the last "
                   f"parameter ends at {end}")

    bufs = _list("buffers", r["buffers"], MAX_BUFFERS, "too_big")
    by_name: dict[str, dict] = {}
    content_total = 0
    content_paths: set[str] = set()
    for i, bf in enumerate(bufs):
        w = f"buffers[{i}]"
        _keys(w, bf, _BUFFER_REQUIRED, _BUFFER_OPTIONAL)
        name = bf["name"]
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise _err("bad_buffer", f"{w}.name {name!r} must match {_NAME_RE.pattern}")
        if name in by_name:
            raise _err("bad_buffer", f"{w}.name {name!r} is used twice")
        by_name[name] = bf
        _int(f"{w}.bytes", bf["bytes"], 1, MAX_BUFFER_BYTES, "bad_buffer")
        _int(f"{w}.align", bf["align"], 1, 256, "bad_buffer")
        if not _is_pow2(bf["align"]):
            raise _err("bad_buffer", f"{w}.align {bf['align']} is not a power of two")
        if bf["source"] not in SOURCES:
            raise _err("bad_buffer", f"{w}.source {bf['source']!r} is not one of {list(SOURCES)}")
        if bf["role"] not in ROLES:
            raise _err("bad_buffer", f"{w}.role {bf['role']!r} is not one of {list(ROLES)}")
        if "arg" in bf:
            _text(f"{w}.arg", bf["arg"], "bad_buffer")
        if "dtype" in bf and (not isinstance(bf["dtype"], str)
                              or not _DTYPE_RE.fullmatch(bf["dtype"])):
            raise _err("bad_buffer", f"{w}.dtype {bf['dtype']!r} must match {_DTYPE_RE.pattern}")
        if "shape" in bf:
            sh = _list(f"{w}.shape", bf["shape"], 16, "bad_buffer")
            for j, d in enumerate(sh):
                _int(f"{w}.shape[{j}]", d, 0, MAX_BUFFER_BYTES, "bad_buffer")
        if "not_recorded" in bf:
            _text(f"{w}.not_recorded", bf["not_recorded"], "bad_buffer")
            if "content" in bf:
                raise _err("bad_buffer", f"{w} ships content and says it was not recorded")
        if "content" in bf:
            ct = bf["content"]
            _keys(f"{w}.content", ct, _CONTENT_KEYS)
            if not isinstance(ct["path"], str) or not _CONTENT_PATH_RE.fullmatch(ct["path"]):
                raise _err("bad_buffer", f"{w}.content.path {ct['path']!r} must be "
                           "launch/<n>.bin")
            if ct["path"] in content_paths:
                raise _err("bad_buffer", f"{w}.content.path {ct['path']!r} is used twice")
            content_paths.add(ct["path"])
            if not isinstance(ct["sha256"], str) or not _SHA_RE.fullmatch(ct["sha256"]):
                raise _err("bad_sha", f"{w}.content.sha256 must be 64 lowercase hex digits")
            if bf.get("dtype") not in CONTENT_DTYPES:
                raise _err("bad_buffer", f"{w} ships content but its dtype "
                           f"{bf.get('dtype')!r} is not an integer or bool type")
            if bf["bytes"] > MAX_CONTENT_BYTES:
                raise _err("too_big", f"{w} ships {bf['bytes']} bytes of content > "
                           f"{MAX_CONTENT_BYTES}")
            content_total += bf["bytes"]
    if content_total > MAX_CONTENT_TOTAL:
        raise _err("too_big", f"the buffers ship {content_total} bytes of content > "
                   f"{MAX_CONTENT_TOTAL}")

    patches = _list("patches", r["patches"], MAX_PARAM_BYTES // 8, "bad_patch")
    sites: set[int] = set()
    bases: dict[str, int] = {}
    last = -8
    for i, p in enumerate(patches):
        w = f"patches[{i}]"
        _keys(w, p, _PATCH_KEYS)
        at = _int(f"{w}.at", p["at"], 0, MAX_PARAM_BYTES, "bad_patch")
        if at % 8:
            raise _err("bad_patch", f"{w}.at {at} is not a multiple of 8")
        if at < last + 8:
            raise _err("bad_patch", f"{w}.at {at} overlaps or is out of order: patches "
                       "are sorted by at")
        last = at
        prm = _param_of(params, at, 8)
        if prm is None:
            raise _err("bad_patch", f"{w}: the 8 bytes at {at} do not lie inside one parameter")
        if p["kind"] not in PATCH_KINDS:
            raise _err("bad_patch", f"{w}.kind {p['kind']!r} is not one of {list(PATCH_KINDS)}")
        if p["kind"] == "tensor_map" and not (
                prm["offset"] == at and prm["bytes"] == 128 and at % 64 == 0):
            raise _err("bad_patch", f"{w} is a tensor_map patch, so it must be the first "
                       "word of a 128-byte parameter at a 64-aligned offset")
        if not isinstance(p["buffer"], str) or p["buffer"] not in by_name:
            raise _err("bad_patch", f"{w}.buffer {p['buffer']!r} names no buffers[] entry")
        bf = by_name[p["buffer"]]
        off = _int(f"{w}.offset", p["offset"], 0, MAX_BUFFER_BYTES, "bad_patch")
        if off >= bf["bytes"]:
            raise _err("bad_patch", f"{w}.offset {off} is not inside buffer "
                       f"{p['buffer']!r} ({bf['bytes']} bytes)")
        al = _int(f"{w}.align", p["align"], 1, 256, "bad_patch")
        if not _is_pow2(al):
            raise _err("bad_patch", f"{w}.align {al} is not a power of two")
        addr = _word(blob, at)
        if addr == 0 or addr % al:
            raise _err("bad_patch", f"{w}: the captured address {addr:#x} is not a "
                       f"multiple of align {al}")
        if pow2_align(addr) != al:
            raise _err("bad_patch", f"{w}.align {al} is not the captured address's "
                       f"alignment ({pow2_align(addr)}, capped at 256)")
        base = addr - off
        if base <= 0:
            raise _err("bad_patch", f"{w}: address {addr:#x} minus offset {off} is not an "
                       "allocation base")
        if bases.setdefault(p["buffer"], base) != base:
            raise _err("bad_patch", f"{w}: patches into buffer {p['buffer']!r} disagree "
                       "about its base address")
        if base % bf["align"] or pow2_align(base) != bf["align"]:
            raise _err("bad_patch", f"{w}: buffer {p['buffer']!r} says align "
                       f"{bf['align']}, its captured base {base:#x} has "
                       f"{pow2_align(base)}")
        sites.add(at)
    spans = sorted((bases[n], bases[n] + by_name[n]["bytes"], n) for n in bases)
    for (b0, e0, n0), (b1, _e1, n1) in zip(spans, spans[1:]):
        if b1 < e0:
            raise _err("bad_buffer", f"buffers {n0!r} and {n1!r} overlap as captured")

    unresolved = _list("unresolved", r["unresolved"], MAX_PARAM_BYTES // 8, "bad_unresolved")
    for i, u in enumerate(unresolved):
        w = f"unresolved[{i}]"
        _keys(w, u, _UNRESOLVED_KEYS)
        at = _int(f"{w}.at", u["at"], 0, MAX_PARAM_BYTES, "bad_unresolved")
        if at % 8 or _param_of(params, at, 8) is None:
            raise _err("bad_unresolved", f"{w}.at {at} is not an 8-aligned word inside "
                       "one parameter")
        if at in sites:
            raise _err("bad_unresolved", f"{w}.at {at} is also a patch site")
        sites.add(at)
        if not isinstance(u["value"], str) or not _HEX_RE.fullmatch(u["value"]) \
                or int(u["value"], 16) != _word(blob, at):
            raise _err("bad_unresolved", f"{w}.value must be the word at {at} as "
                       "lowercase 0x-hex")
        _text(f"{w}.why", u["why"], "bad_unresolved")
    tables = _list("pointer_tables", r["pointer_tables"], MAX_BUFFERS, "bad_pointer_table")
    seen_t: set[str] = set()
    for i, t in enumerate(tables):
        w = f"pointer_tables[{i}]"
        _keys(w, t, _TABLE_KEYS)
        if not isinstance(t["buffer"], str) or t["buffer"] not in bases:
            raise _err("bad_pointer_table", f"{w}.buffer {t['buffer']!r} names no patched "
                       "buffer")
        if t["buffer"] in seen_t:
            raise _err("bad_pointer_table", f"{w}.buffer {t['buffer']!r} is listed twice")
        seen_t.add(t["buffer"])
        size = by_name[t["buffer"]]["bytes"]
        hits = _int(f"{w}.hits", t["hits"], 1, size // 8 or 1, "bad_pointer_table")
        first = _list(f"{w}.first", t["first"], MAX_TABLE_FIRST, "bad_pointer_table")
        if not first or len(first) > hits:
            raise _err("bad_pointer_table", f"{w}.first must list 1 to min(hits, "
                       f"{MAX_TABLE_FIRST}) offsets")
        prev = -8
        for j, o in enumerate(first):
            _int(f"{w}.first[{j}]", o, 0, size - 8 if size >= 8 else 0, "bad_pointer_table")
            if o % 8 or o < prev + 8:
                raise _err("bad_pointer_table", f"{w}.first must be sorted 8-aligned "
                           "offsets inside the buffer")
            prev = o

    if "scalars" in r:
        for i, s in enumerate(_list("scalars", r["scalars"], MAX_PARAM_BYTES, "bad_scalar")):
            w = f"scalars[{i}]"
            _keys(w, s, _SCALAR_KEYS)
            at = _int(f"{w}.at", s["at"], 0, MAX_PARAM_BYTES, "bad_scalar")
            n = _int(f"{w}.bytes", s["bytes"], 1, 128, "bad_scalar")
            if _param_of(params, at, n) is None:
                raise _err("bad_scalar", f"{w} does not lie inside one parameter")
            if any(x < at + n and at < x + 8 for x in sites):
                raise _err("bad_scalar", f"{w} overlaps a patch or unresolved site")
            _text(f"{w}.type", s["type"], "bad_scalar", 32)
            try:
                json.dumps(s["value"], allow_nan=False)
            except (TypeError, ValueError):
                raise _err("bad_scalar", f"{w}.value is not plain JSON") from None

    unused = sorted(set(by_name) - set(bases))
    if unused:
        raise _err("bad_buffer", f"buffer(s) {unused} are not the target of any patch")
    return r


def content_paths(r: Mapping) -> dict[str, str]:
    return {bf["content"]["path"]: bf["content"]["sha256"]
            for bf in r["buffers"] if "content" in bf}


def validate_launch(obj: Any, files: Mapping[str, bytes] | None = None, *,
                    cubin: bytes | None = None, cubin_sha256: str | None = None) -> dict:
    """Validate one ``import-launch@1`` record -> it, else :class:`LaunchError`. ``files``: the
    ``launch/<n>.bin`` content its buffers name, each with its sha256 and exact size, nothing
    else. ``cubin_sha256``: the cubin it must name. ``cubin``: its bytes, so the symbol must be a
    kernel there and ``params`` its ``KPARAM_INFO``."""
    if isinstance(obj, (bytes, bytearray, str)):
        raw = obj.encode() if isinstance(obj, str) else bytes(obj)
        if len(raw) > MAX_RECORD_BYTES:
            raise _err("too_big", f"the launch record is {len(raw)} bytes > {MAX_RECORD_BYTES}")
        try:
            obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup,
                             parse_constant=_no_const)
        except (UnicodeDecodeError, ValueError) as e:
            raise _err("bad_type", f"the launch record is not JSON: {e}") from None
    else:
        try:
            n = len(json.dumps(obj, separators=(",", ":")).encode())   # NaN: refused later
        except (TypeError, ValueError):
            raise _err("bad_type", "the launch record is not plain JSON") from None
        if n > MAX_RECORD_BYTES:
            raise _err("too_big", f"the launch record is {n} bytes > {MAX_RECORD_BYTES}")
    r = check_record(obj)
    files = {} if files is None else dict(files)
    want = content_paths(r)
    extra = sorted(set(files) - set(want))
    if extra:
        raise _err("unlisted_file", f"file(s) no buffer names as content: {extra}")
    sizes = {bf["content"]["path"]: bf["bytes"] for bf in r["buffers"] if "content" in bf}
    for path, sha in want.items():
        if path not in files:
            raise _err("missing_file", f"a buffer names content {path!r}, which is missing")
        data = files[path]
        if len(data) != sizes[path]:
            raise _err("bad_buffer", f"content {path!r} is {len(data)} bytes; its buffer "
                       f"is {sizes[path]}")
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise _err("sha_mismatch", f"content {path!r} has sha256 {got}, the record "
                       f"says {sha}")
    if cubin is not None:
        got = hashlib.sha256(cubin).hexdigest()
        if cubin_sha256 is not None and got != cubin_sha256:
            raise ValueError("cubin and cubin_sha256 disagree")
        cubin_sha256 = got
    if cubin_sha256 is not None and r["cubin_sha256"] != cubin_sha256:
        raise _err("launch_cubin_mismatch", f"the launch names cubin "
                   f"{r['cubin_sha256'][:12]}…, not {cubin_sha256[:12]}…")
    if cubin is not None:
        check_layout(r, cubin)
    return r


def kparam_layout(cubin: bytes, symbol: str) -> list[dict] | None:
    """``[{offset, bytes}]`` from the kernel's ``KPARAM_INFO``, or None without that kernel."""
    from . import cubin as C
    k = C.kernels(cubin).get(symbol)
    if k is None:
        return None
    return [{"offset": off, "bytes": size} for _, off, size in k["params"]]


def check_layout(r: Mapping, cubin: bytes) -> None:
    lay = kparam_layout(cubin, r["symbol"])
    if lay is None:
        raise _err("unknown_kernel", f"the cubin has no kernel {r['symbol'][:80]!r}")
    if lay != list(r["params"]):
        raise _err("param_layout_mismatch", f"params ({len(r['params'])} entries) are "
                   f"not the cubin's KPARAM_INFO for {r['symbol'][:80]!r} "
                   f"({len(lay)} entries)")


def record_id(r: Mapping) -> str:
    """sha256 of the record's canonical JSON (the serve's ``launches/<sha12>.json``, §8.4)."""
    return hashlib.sha256(canonical_json(r)).hexdigest()


def canonical_json(r: Mapping) -> bytes:
    return json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _no_dup(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise _err("bad_type", f"the launch record repeats the key {k!r}")
        out[k] = v
    return out


def _no_const(name):
    raise _err("bad_type", f"the launch record holds {name}, which is not JSON")
