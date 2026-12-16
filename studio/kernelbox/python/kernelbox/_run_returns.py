"""run_cubin@1 outputs: their specs and roles, what each brings back (inline,
head or volume), and the expected compare."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import threading
import time
import zlib

from typing import Any, NamedTuple

from rsi_core import distribution
from ._container_usage import in_modal_container
from ._run_buffers import (
    _DIGEST_SLICE_BYTES, _MAX_DECODED_BLOB_BYTES, _MAX_RUN_OUTPUTS, _check_output_recipes,
    _decode_blob, _device_sha256, _seed_raw_bytes, _seed_tensor_like, _spec_elem,
    zero_cuda_tensors,
)

_MAX_SHARE = 1.7976931348623157e308    # the largest double: an overflowing relative error


# Raw (pre-compression) ceilings for inline returns; the MCP client caps
# responses at 64 MiB aggregate.
_DEFAULT_RETURN_MAX_BYTES = 16 * 1024 * 1024


# Raw inline bytes one item may return in all: KernelScope's 64 MiB budget for a direct connection
# (its abi.py:READBACK_LOCAL_BYTES) plus 16 MiB of room, for the head glimpses KernelScope leaves
# uncounted (at most 128 KiB, 32 outputs of 4 KiB) and an operator's KSCOPE_READBACK_TOTAL_BYTES or a
# trace's readback_bytes a little above it. server_status advertises it as max_return_total_bytes, and
# KernelScope stays under it.
_MAX_RETURN_TOTAL_BYTES = 80 * 1024 * 1024


# Past this raw size a zlib trial stops being cheap; the budget is shared
# across an item's outputs.
_INLINE_COMPRESS_TRY_BYTES = 16 * 1024 * 1024


# Item-wide cap on inline b64 characters: the result leg dies near 2 MiB on Modal.
_MAX_INLINE_WIRE_BYTES = 1_500_000


_WORST_K = 8


# "input": the plan only reads the buffer. "probe": its values change every
# launch, so checks and default repeats skip it and it takes no `expected`.
OUTPUT_ROLES = ("input", "output", "probe")


BENCH_PROBE_NOTE = (
    "outputs %s have role probe: the check launch after the timed launches "
    "did not compare them (their values change every launch), and they are "
    "never verified; every other output was checked as usual")


def probe_outputs(outputs_norm) -> list:
    return [i for i, o in enumerate(outputs_norm or ())
            if isinstance(o, dict) and o.get("role") == "probe"]


def _normalize_outputs(outputs: Any, *, label: str = "") -> list[dict]:
    """Checked, normalized outputs. Torch-free: the MCP router runs it at
    submit time with the item's ``label`` so refusals match the worker's."""
    pre = f"{label}." if label else ""
    if not isinstance(outputs, list) or not outputs:
        raise ValueError(f"{label or 'payload'}.outputs must be a non-empty list")
    if len(outputs) > _MAX_RUN_OUTPUTS:
        raise ValueError(
            f"{label or 'payload'}.outputs too long: {len(outputs)} > "
            f"{_MAX_RUN_OUTPUTS} outputs per item. Each item is its own run "
            "of the whole plan, so pack several buffers into one output and "
            "point each kernel parameter into it with "
            "{'ptr': 'output', 'idx': N, 'offset': BYTES}; a buffer you do "
            "not need back can live in scratch ({'ptr': 'scratch', "
            "'offset': BYTES}; kernel_scratch_mib sets its size)")
    norm = []
    for i, o in enumerate(outputs):
        if isinstance(o, str):
            o = {"spec": o}
        if not isinstance(o, dict) or not isinstance(o.get("spec"), str) \
                or not o["spec"]:
            raise ValueError(
                f"{pre}outputs[{i}] must be a spec string or a dict with "
                "'spec', e.g. {'spec': 'float32;n=4096'}")
        o = _check_output_recipes(o, label=f"{pre}outputs[{i}]")
        role = o.get("role")
        if role is not None and (not isinstance(role, str)
                                 or role not in OUTPUT_ROLES):
            raise ValueError(
                f"{pre}outputs[{i}].role must be 'input' (the plan only "
                "reads this buffer), 'output' (it writes it; the "
                "default) or 'probe' (it writes values that change every "
                "launch, such as timestamps: returned, never checked), "
                f"got {role!r}")
        if o.get("reference") is not None:
            if role == "probe":
                raise ValueError(
                    f"{pre}outputs[{i}]: role 'probe' with a 'reference': a "
                    "probe output changes every launch and is never verified, "
                    "so it takes no reference; drop one of the two")
            o = dict(o, reference=check_output_reference(
                o["reference"], label=f"{pre}outputs[{i}].reference"))
            check_argmax_row(o["reference"].get("argmax_row"), _spec_static_count(o["spec"]),
                             label=f"{pre}outputs[{i}].reference")
        if role == "probe" and o.get("expected") is not None:
            raise ValueError(
                f"{pre}outputs[{i}]: role 'probe' with an 'expected': a "
                "probe output changes every launch and is never verified, "
                "so it takes no expected; drop one of the two")
        if isinstance(o.get("expected"), dict):
            check_expected_judging(o["expected"], o["spec"], label=f"{pre}outputs[{i}].expected")
        if o.get("place") is not None:
            # Check the value, not just the type: an empty string would run
            # unplaced, and a typo must isolate the item in _group_key
            # instead of faulting a shared session.
            from .locality import POLICIES
            allowed = sorted(POLICIES) + ["both"]
            place = o["place"]
            if (not isinstance(place, str)
                    or place.strip().lower() not in allowed):
                raise ValueError(
                    f"{pre}outputs[{i}].place {place!r} invalid; pick from "
                    f"{allowed}")
        from . import _page_side_run, _sm_side_run
        if _page_side_run.is_fill(o.get("seed")):
            o = dict(o, seed=_page_side_run.validate_seed(
                i, o["seed"], len(outputs)))
        elif _sm_side_run.is_fill(o.get("seed")):
            o = dict(o, seed=_sm_side_run.validate_seed(i, o["seed"]))
        if o.get(_sm_side_run.MEASURED_ON) is not None:
            o = dict(o, measured_on=_sm_side_run.validate_measured_on(
                i, o[_sm_side_run.MEASURED_ON]))
        ret = o.get("return")
        if ret is not None:
            if not isinstance(ret, dict):
                raise ValueError(f"{pre}outputs[{i}].return must be a dict")
            unknown = sorted(str(k) for k in ret if k not in RETURN_KEYS)
            if unknown:
                # an ignored key would change what comes back silently
                raise ValueError(
                    f"{pre}outputs[{i}].return: unknown keys "
                    f"{', '.join(repr(k) for k in unknown)}; this worker "
                    f"reads {sorted(RETURN_KEYS)}")
            mode = ret.get("mode", "inline")
            if "hash" in ret and not isinstance(ret["hash"], bool):
                raise ValueError(f"{pre}outputs[{i}].return.hash must be a bool")
            if mode not in ("inline", "full", "none", "volume", "head"):
                raise ValueError(
                    f"{pre}outputs[{i}].return.mode must be 'inline', 'full', "
                    "'volume', 'head' or 'none'")
            if mode == "full":
                ret = dict(ret, mode="inline")
                o = dict(o, **{"return": ret})
            iu = ret.get("inline_up_to")
            if iu is not None and (isinstance(iu, bool)
                                   or not isinstance(iu, int) or iu <= 0):
                raise ValueError(
                    f"{pre}outputs[{i}].return.inline_up_to must be a positive "
                    "int (bytes) or absent")
            layout = ret.get("layout", "flat")
            if ret.get("hash") is False and layout != "flat":
                raise ValueError(f"{pre}outputs[{i}].return.hash=false requires layout='flat'")
            if layout not in ("flat", "count_prefixed"):
                raise ValueError(
                    f"{pre}outputs[{i}].return.layout must be 'flat' or "
                    "'count_prefixed'")
            if mode == "head":
                # preflight: a bad glimpse size must fail before any GPU work
                hb2 = ret.get("head_bytes", _DEFAULT_HEAD_BYTES)
                if isinstance(hb2, bool) or not isinstance(hb2, int) \
                        or not (0 < hb2 <= _MAX_HEAD_BYTES):
                    raise ValueError(
                        f"{pre}outputs[{i}].return.head_bytes must be an int in "
                        f"1..{_MAX_HEAD_BYTES}")
            if layout == "count_prefixed":
                rb = ret.get("record_bytes")
                if not isinstance(rb, int) or rb <= 0:
                    raise ValueError(
                        f"{pre}outputs[{i}].return: count_prefixed needs a "
                        "positive int 'record_bytes'")
                hb = ret.get("header_bytes", 4)
                if not isinstance(hb, int) or hb < 4:
                    raise ValueError(
                        f"{pre}outputs[{i}].return.header_bytes must be an int "
                        ">= 4 (the u32 count lives at offset 0)")
            if "offset" in ret:
                _check_offset_request(ret, o["spec"], mode=mode, layout=layout,
                                      label=f"{pre}outputs[{i}].return.offset")
        norm.append(dict(o))
    return norm


# return.mode "head": the result leg carries the first head_bytes, the full
# trimmed bytes go to returns/ on the task-store volume, so the common case
# never crosses Modal's 8 KiB async-result cap at any tensor size.
_DEFAULT_HEAD_BYTES = 64          # 16 float32 values


_MAX_HEAD_BYTES = 4096            # stays well under the async-result cap


# An output with no `return` comes back inline up to this size and capped
# (head + sha256 + nbytes) above it: one forgotten field costs ~88 KB of
# base64 instead of 21 MiB.
DEFAULT_INLINE_CAP_BYTES = 64 * 1024


# what a capped output still carries: its first bytes, and as numbers
_CAPPED_HEAD_BYTES = 256


_CAPPED_HEAD_VALUES = 16


# A small whole-buffer inline output also carries "values" as JSON numbers,
# so an agent with no shell reads them. A hardened Modal container returns
# only ~7.6 KB inline before spilling to the volume, so this stays small.
SMALL_OUTPUT_VALUES = 128


# Byte cap on one entry's "values" JSON plus its "data" base64: every
# 128-element f32/i32/u32 output fits (~2.9 KB worst case); a wide f64 one may
# not and then carries no "values", so it never pushes a probe into a spill.
SMALL_OUTPUT_VALUES_BYTES = 3 * 1024


def _device_trim_extent(data, trim: "_Trim", host=None) -> tuple[int, int | None]:
    """_trim_extent of ``data`` (a 1-D uint8 tensor: the output from the return's offset on) under
    ``trim``. Only a count_prefixed layout reads anything, its 4-byte header: from ``host``, the same
    bytes already copied to host, when given, else from the device."""
    header = b""
    if trim.sizes is not None:
        header = bytes(host[:4]) if host is not None else bytes(data[:4].cpu().numpy())
    return _trim_extent(data.numel(), header, trim)


def _declared_unsigned(spec, dtype) -> bool:
    """Whether ``spec`` declares an unsigned type the worker allocates as a
    signed torch dtype ('uint32' is torch.int32): its values read unsigned."""
    if not isinstance(spec, str) or dtype.is_floating_point \
            or dtype.is_complex or not dtype.is_signed:
        return False
    name = spec.split(";")[0].strip()
    from ._spec_parse import _DTYPE_MAP
    return name in _DTYPE_MAP and name.startswith("u")


def _return_max_bytes(ret: dict):
    """The return's own ``max_bytes``, else the mode's default. A volume blob
    does not ride the result leg, so it defaults to the whole buffer up to the
    blob cap (a 32 MiB output once came back as a complete-looking 16 MiB)."""
    if "max_bytes" in ret:
        return ret["max_bytes"]
    if ret.get("mode") == "volume":
        return _MAX_DECODED_BLOB_BYTES
    return _DEFAULT_RETURN_MAX_BYTES


def _check_return_fits(ret: dict, nbytes: int, *, label: str) -> None:
    """Refuse a flat volume return past the blob cap when no max_bytes was
    named: a silent cut is the defect this guards."""
    want = nbytes - _return_offset(ret)
    if (ret.get("mode") == "volume" and "max_bytes" not in ret
            and ret.get("layout", "flat") == "flat"
            and want > _MAX_DECODED_BLOB_BYTES):
        raise ValueError(
            f"{label}: a volume return of {want} bytes is past the "
            f"{_MAX_DECODED_BLOB_BYTES}-byte blob cap; set return.max_bytes "
            f"(at most {_MAX_DECODED_BLOB_BYTES}) to take a slice (page the "
            "rest with return.offset), or split the output")


# Any other outputs[i].return key is refused: an ignored key would come back
# as if honoured (an ignored `offset` returns the prefix).
RETURN_KEYS = frozenset({"mode", "max_bytes", "hash", "layout", "header_bytes",
                         "record_bytes", "head_bytes", "inline_up_to", "offset"})


def _return_offset(ret) -> int:
    return ret.get("offset", 0) if isinstance(ret, dict) else 0


def _spec_static_size(spec) -> tuple:
    """(element bytes, buffer bytes) a spec states on its own, torch-free and
    NumPy-free, so the router can judge an offset and the outputs' total at
    submit time on its event loop; None where the launch decides. The
    worker judges again on resolved sizes."""
    from kerneltools.run_echoes import ELEM_BYTES
    if not isinstance(spec, str):
        return None, None
    parts = spec.split(";")
    if parts[0].strip() == "bool":
        elem = 1
    else:
        short = _spec_elem(spec)
        elem = ELEM_BYTES.get(short) if short else None
    from ._spec_bytes import _literal_count     # the worker's count reading
    n = None
    for part in parts[1:]:
        part = part.strip()
        if not part.startswith("n="):
            continue
        try:
            n = _literal_count(part[2:])
        except ValueError:
            n = None
    return elem, (n * elem if elem is not None and n is not None else None)


def _offset_refusal(off: int, *, elem, nbytes) -> "str | None":
    """Why ``off`` cannot start a slice of the buffer, or None. 0 always can."""
    if elem and off % elem:
        return (f"{off} is not a multiple of {elem} (the output's element "
                "size in bytes)")
    if nbytes is not None and off and off >= nbytes:
        return (f"{off} is at or past the end of the {nbytes}-byte buffer "
                f"(a slice starts below {nbytes})")
    return None


def _check_offset_request(ret: dict, spec, *, mode: str, layout: str,
                          label: str) -> None:
    off = ret["offset"]
    if isinstance(off, bool) or not isinstance(off, int) or off < 0:
        raise ValueError(
            f"{label} must be an int >= 0 (the byte of the buffer the "
            f"returned slice starts at), got {off!r}")
    if mode == "none":
        raise ValueError(
            f"{label}: mode 'none' returns no bytes, so an offset means "
            "nothing; drop it, or pick a mode that returns bytes")
    if layout != "flat":
        raise ValueError(
            f"{label}: layout 'count_prefixed' reads its count at byte 0 of "
            "the buffer; an offset is for layout 'flat' only")
    elem, nbytes = _spec_static_size(spec)
    why = _offset_refusal(off, elem=elem, nbytes=nbytes)
    if why:
        raise ValueError(f"{label} {why}")


def _check_output_returns(torch, os_, outputs_norm) -> None:
    """Preflight on the resolved output sizes, so a refused return costs no launch."""
    for i, ((dt, count), o) in enumerate(zip(os_, outputs_norm)):
        ret = o.get("return")
        if not isinstance(ret, dict) or (ret.get("mode") != "volume"
                                         and "offset" not in ret):
            continue
        if not isinstance(dt, torch.dtype):
            dt = getattr(torch, str(dt).replace("torch.", ""), torch.float32)
        elem = torch.empty(0, dtype=dt).element_size()
        nbytes = int(count) * elem
        if "offset" in ret:
            why = _offset_refusal(_return_offset(ret), elem=elem, nbytes=nbytes)
            if why:
                raise ValueError(f"outputs[{i}].return.offset {why}")
        _check_return_fits(ret, nbytes, label=f"outputs[{i}].return")


class _Trim(NamedTuple):
    """What a return's trim reads from it: its max_bytes (its own, else the mode's default), its
    layout, and, for a count_prefixed layout of at least 4 bytes, (header_bytes, record_bytes) as
    int() converted them, else None. _read_trim reads each once, in main's order (_trim_returned at
    35499e5404); a value read again after the conversions could differ, since int() may change the
    return it belongs to."""
    max_bytes: int
    layout: str
    sizes: "tuple[int, int] | None"


def _read_trim(ret: dict, nbytes: int) -> _Trim:
    """``ret``'s _Trim on a buffer of ``nbytes`` bytes, raising main's refusals in main's order: a
    max_bytes that is no positive int (ValueError), then a header_bytes or record_bytes that int()
    refuses (ValueError or TypeError) or a missing record_bytes (KeyError)."""
    max_bytes = _return_max_bytes(ret)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("return.max_bytes must be a positive int")
    layout = ret.get("layout", "flat")
    sizes = None
    if layout == "count_prefixed" and nbytes >= 4:
        sizes = (int(ret.get("header_bytes", 4)), int(ret["record_bytes"]))
    return _Trim(max_bytes, layout, sizes)


def _trim_extent(nbytes: int, header, trim: _Trim) -> tuple[int, int | None]:
    """(how many leading bytes of an ``nbytes``-long buffer ``trim`` keeps, count or None), where
    ``header`` is the buffer's first 4 bytes, which only a count_prefixed layout reads. The count is
    the length of ``buffer[:end]`` for the end the policy names, as main sliced it: a header_bytes or
    record_bytes that makes that end negative keeps all but its last -end bytes."""
    if trim.layout == "count_prefixed":
        import struct
        if nbytes < 4:
            return min(nbytes, trim.max_bytes), None
        (count,) = struct.unpack_from("<I", header, 0)
        hb, rb = trim.sizes
        want = hb + count * rb
        return len(range(nbytes)[:min(want, nbytes, trim.max_bytes)]), count
    return min(nbytes, trim.max_bytes), None


def _trim_returned(raw: bytes | memoryview, ret: dict) -> tuple[bytes | memoryview, int | None]:
    """(returned prefix, count or None) under the return's policy."""
    keep, count = _trim_extent(len(raw), raw[:4], _read_trim(ret, len(raw)))
    return raw[:keep], count


def _head_bytes_error(label: str) -> ValueError:
    return ValueError(f"{label}: return.head_bytes must be an int in 1..{_MAX_HEAD_BYTES}")


def _blob_cap_error(label: str, what: str, nbytes: int) -> ValueError:
    return ValueError(f"{label}: a {what} of {nbytes} {'full bytes' if what == 'head return' else 'bytes'} "
                      f"exceeds the {_MAX_DECODED_BLOB_BYTES}-byte blob cap")


class _ReturnRead(NamedTuple):
    """What an output's return reads from ``ret`` to cut and encode its bytes: the mode (read by the
    caller before anything is converted), the trim (_read_trim, whose _return_max_bytes reads the mode
    again for max_bytes' default when max_bytes is absent, as main's did), and the head_bytes (mode
    head) and inline_up_to (any other mode) that main read after the trim.

    The byte-identity with main holds only for a return spec built from exact instances of dict,
    list, str, int, float, bool and None, and from numpy's own scalar types (np.float64, np.str_ and
    the rest, though some subclass float or str). Any other object is not refused for its type and
    may give results that differ from main's: any other type, and any other subclass of a listed
    type that overrides a method (a comparison, an arithmetic operator, get() or anything else),
    because this code reads, tests, compares, adds and slices some values in other places, orders or
    numbers of times than main did. Examples, not a full list: past the early return for mode none
    with hash False, _output_return reads ``hash`` once where main read it twice; it tests
    ``mode != "none"`` where main's _encode_return tested ``mode == "none"``; and lengths are taken
    with min() (_trim_extent's max_bytes, _check_return_size's head_bytes) and added up where main
    sliced and took len()."""
    mode: str
    trim: _Trim
    head_bytes: "int | None"
    inline_up_to: Any


def _read_return(ret: dict, nbytes: int, mode: str, *, label: str) -> _ReturnRead:
    """``ret``'s _ReturnRead on a buffer of ``nbytes`` bytes, whatever they hold, raising what main's
    _encode_return raised for ``ret`` itself, in main's order and with main's exception types:
    _read_trim's refusals, then a head return's bad head_bytes. Nothing of the output is read, so
    _output_return refuses these before any copy."""
    trim = _read_trim(ret, nbytes)
    head_bytes = inline_up_to = None
    if mode == "head":
        head_bytes = ret.get("head_bytes", _DEFAULT_HEAD_BYTES)
        if isinstance(head_bytes, bool) or not isinstance(head_bytes, int) \
                or not (0 < head_bytes <= _MAX_HEAD_BYTES):
            raise _head_bytes_error(label)
    else:
        inline_up_to = ret.get("inline_up_to")
    return _ReturnRead(mode, trim, head_bytes, inline_up_to)


def _check_return_size(nbytes: int, read: _ReturnRead, *, total_returned: int, label: str) -> None:
    """Raise what _encode_return raises for a returned prefix of ``nbytes`` bytes under ``read``, from
    its length alone, so _output_return refuses before it copies a byte. The one case a length
    cannot decide, a volume return with inline_up_to that its zlib may bring inline, is left to
    _encode_return; it holds at most the item's inline total (80 MiB)."""
    if read.mode == "none":
        return
    if read.mode == "head":
        head = min(read.head_bytes, nbytes)
        if total_returned + head > _MAX_RETURN_TOTAL_BYTES:
            raise ValueError(
                f"inline returns exceed {_MAX_RETURN_TOTAL_BYTES} bytes "
                "total; lower return.head_bytes or use mode='none'")
        if nbytes > head and nbytes > _MAX_DECODED_BLOB_BYTES:
            raise _blob_cap_error(label, "head return", nbytes)
        return
    if read.mode == "volume":
        may_inline = (isinstance(read.inline_up_to, int) and 0 < nbytes
                      and total_returned + nbytes <= _MAX_RETURN_TOTAL_BYTES)
        if nbytes > _MAX_DECODED_BLOB_BYTES and not may_inline:
            raise _blob_cap_error(label, "volume return", nbytes)
        return
    if total_returned + nbytes > _MAX_RETURN_TOTAL_BYTES:
        raise ValueError(
            f"inline returns exceed {_MAX_RETURN_TOTAL_BYTES} "
            "bytes total; lower return.max_bytes, use mode='volume' "
            "or mode='none'")


# Mode "volume" writes the trimmed bytes to the task-store volume instead of
# the result leg (which dies near 2 MiB on Modal); fetch_blob pages them home.
def _returns_root() -> str:
    from .result_spill import _root
    return _root()


def _write_return_to_volume(trimmed: bytes | memoryview, *, label: str) -> dict:
    from .returns_store import write_return
    try:
        ref = write_return(trimmed, _returns_root())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{label}: return.mode 'volume' could not write "
                         f"to the task-store volume ({exc})") from exc
    return {"encoding": "volume", "file": ref["file"],
            "sha256": ref["sha256"], "returned_bytes": ref["bytes"]}


def _encode_return(raw: bytes | memoryview, ret: dict, *, total_returned: int,
                   label: str, acct: dict | None = None) -> tuple[dict, int]:
    """One output's return block -> (result entry fields, running inline total).
    ``acct`` is the item-wide accounting ({"wire": b64 chars inlined, "trial":
    raw bytes spent on compression trials}); pass one dict across an item's
    outputs so the aggregate gates hold."""
    if acct is None:
        acct = {"wire": 0, "trial": 0}
    mode = ret.get("mode", "inline")
    if mode == "none":
        return {"returned_bytes": 0, "encoding": "none"}, total_returned
    read = _read_return(ret, len(raw), mode, label=label)
    keep, count = _trim_extent(len(raw), raw[:4], read.trim)
    return _encode_trimmed(raw[:keep], count, read, total_returned=total_returned, label=label,
                           acct=acct)


def _encode_trimmed(trimmed: bytes | memoryview, count, read: _ReturnRead, *, total_returned: int,
                    label: str, acct: dict) -> tuple[dict, int]:
    """_encode_return's work on ``trimmed``, the prefix ``read.trim`` keeps, with its ``count``:
    _output_return cuts that prefix on the device and calls this, so it is cut once. Every value it
    needs from the return comes in ``read``, read once, as main read it."""
    # every refusal comes before acct changes. Main's head return added its glimpse's wire size to
    # acct before refusing its rest at the blob cap; no caller can see that difference, because each
    # one fails the item on a refusal or puts acct back as it was
    _check_return_size(len(trimmed), read, total_returned=total_returned, label=label)
    mode = read.mode
    if mode == "head":
        head = trimmed[:read.head_bytes]
        total_returned += len(head)
        entry = {"returned_bytes": len(head), "encoding": "zlib+b64",
                 "data": base64.b64encode(zlib.compress(head, 6)).decode(),
                 "head_bytes": len(head), "full_bytes": len(trimmed)}
        acct["wire"] += len(entry["data"])
        if len(trimmed) > len(head):
            # the rest is fetchable briefly: returns/ reaps in minutes (_check_return_size held it
            # to the blob cap)
            vol = _write_return_to_volume(trimmed, label=label)
            from ._receipts import ArtifactReceipt, emit_receipt
            emit_receipt(ArtifactReceipt(
                relpath=vol["file"], sha256=vol["sha256"], nbytes=len(trimmed),
                kind="head_full", commit_policy="behind",
            ))
            entry["full"] = {"file": vol["file"], "sha256": vol["sha256"],
                             "nbytes": len(trimmed)}
        if count is not None:
            entry["count"] = count
        return entry, total_returned
    # volume + inline_up_to: bytes that fit ride inline, raw or once their zlib
    # fits, which beats a volume write + fetch_blob (6.6-6.9 s measured). The
    # raw-fit branch is older and judges raw bytes (its b64 may exceed
    # inline_up_to by 4/3); the compressed branch bounds the actual b64 by
    # inline_up_to and the item-wide wire cap.
    iu = read.inline_up_to
    z = None
    if mode == "volume" and isinstance(iu, int) and 0 < len(trimmed) \
            and total_returned + len(trimmed) <= _MAX_RETURN_TOTAL_BYTES:
        if len(trimmed) <= iu:
            mode = "inline"
        elif acct["trial"] + len(trimmed) <= _INLINE_COMPRESS_TRY_BYTES:
            acct["trial"] += len(trimmed)
            z = zlib.compress(trimmed, 6)
            b64n = (len(z) + 2) // 3 * 4
            if b64n <= iu and acct["wire"] + b64n <= _MAX_INLINE_WIRE_BYTES:
                mode = "inline"
            else:
                z = None
    if mode == "volume":
        # the one blob-cap case _check_return_size leaves undecided: inline_up_to's zlib did not fit
        if len(trimmed) > _MAX_DECODED_BLOB_BYTES:
            raise _blob_cap_error(label, "volume return", len(trimmed))
        entry = _write_return_to_volume(trimmed, label=label)
        from ._receipts import ArtifactReceipt, emit_receipt
        emit_receipt(ArtifactReceipt(
            relpath=entry["file"], sha256=entry.get("sha256", ""), nbytes=len(trimmed),
            kind="volume_return", commit_policy="now",
        ))
    else:
        # an inline return past the item's total was refused by _check_return_size; one that came
        # inline from volume fits it by its own test
        total_returned += len(trimmed)
        if z is None:
            z = zlib.compress(trimmed, 6)
        entry = {"returned_bytes": len(trimmed), "encoding": "zlib+b64",
                 "data": base64.b64encode(z).decode()}
        acct["wire"] += len(entry["data"])
    if count is not None:
        entry["count"] = count
    return entry, total_returned


def _return_policy(o: dict) -> dict:
    """The output's own return, or ``{"mode": "capped"}`` when it named none
    (inline up to DEFAULT_INLINE_CAP_BYTES, else head + sha256)."""
    ret = o.get("return")
    return {"mode": "capped"} if ret is None else ret


def _head_values(flat, count: int, *, unsigned: bool = False) -> "list | None":
    """The first ``count`` elements as JSON values, or None (complex, or a
    failed read). A float is the shortest decimal that casts back to the same
    value in its own type (0.1 in f16 is 0.1), non-finite ones the strings
    "nan"/"inf"/"-inf"; with ``unsigned`` a signed buffer reads unsigned."""
    import math
    import torch
    try:
        head = flat[:count].detach().cpu()
        if head.dtype.is_complex:
            return None
        if not head.dtype.is_floating_point:
            if unsigned:
                mask = (1 << (8 * head.element_size())) - 1
                return [v & mask for v in head.tolist()]
            return head.tolist()
        exact = head.double().tolist()     # every float type fits in f64
        out: list = [None] * len(exact)
        todo = []
        for i, v in enumerate(exact):
            if math.isnan(v):
                out[i] = "nan"
            elif math.isinf(v):
                out[i] = "inf" if v > 0 else "-inf"
            else:
                todo.append(i)
        # 17 significant digits always round-trip an f64, so this ends
        for digits in range(1, 18):
            if not todo:
                break
            cand = [float(f"{exact[i]:.{digits}g}") for i in todo]
            back = torch.tensor(cand, dtype=torch.float64).to(
                head.dtype).double().tolist()
            left = []
            for i, c, b in zip(todo, cand, back):
                if b == exact[i]:
                    out[i] = c
                else:
                    left.append(i)
            todo = left
        return None if todo else out
    except Exception:                                     # noqa: BLE001
        return None


def _capped_return(torch, t, nbytes: int, *, total_returned: int,
                   label: str, acct: dict,
                   spec: "str | None" = None) -> tuple[dict, int]:
    """An output with no `return` over DEFAULT_INLINE_CAP_BYTES: the whole
    buffer's sha256, its first bytes and values, and how to get all of it.
    The prefix is ``head``, not ``data``, so a decoder expecting the whole
    buffer fails loudly."""
    import re as _re
    flat = t.detach().reshape(-1).contiguous()
    data = flat.view(torch.uint8)
    if data.numel() <= _DIGEST_SLICE_BYTES:
        raw = memoryview(data.cpu().numpy())       # one copy serves the digest and the head
        sha, head = hashlib.sha256(raw).hexdigest(), bytes(raw[:_CAPPED_HEAD_BYTES])
    else:
        sha, head = _device_sha256(data), bytes(data[:_CAPPED_HEAD_BYTES].cpu().numpy())
    m = _re.search(r"outputs\[(\d+)\]", label)
    where = f"outputs[{m.group(1)}]" if m else "the output"
    entry = {
        "nbytes": nbytes, "sha256": sha,
        "encoding": "capped", "returned_bytes": len(head),
        "head": base64.b64encode(head).decode(),
        "head_dtype": str(t.dtype).replace("torch.", ""),
    }
    unsigned = _declared_unsigned(spec, t.dtype)
    if unsigned:
        entry["head_dtype"] = spec.split(";")[0].strip()
    vals = _head_values(flat, _CAPPED_HEAD_VALUES, unsigned=unsigned)
    if vals is not None:
        entry["head_values"] = vals
    entry["capped"] = (
        f"{nbytes} bytes is over the {DEFAULT_INLINE_CAP_BYTES}-byte inline "
        f"cap for an output with no 'return': only the first {len(head)} "
        f"bytes came back (head, base64). All of it: {where}.return = "
        "{'mode': 'full'} (inline, up to 16 MiB) or {'mode': 'volume'} "
        "(fetch_blob pages it, up to 256 MiB); {'mode': 'none'} keeps only "
        "the sha256.")
    acct["wire"] += len(entry["head"])
    return entry, total_returned + len(head)


def _output_return(torch, t, ret, *, total_returned, label, acct,
                   spec: "str | None" = None):
    """Touches no device data when neither bytes nor a digest is wanted.
    Numbers follow the declared ``spec``, so a 'uint32' held as int32 reads
    unsigned."""
    nbytes = t.numel() * t.element_size()
    if ret.get("mode") == "capped":
        if nbytes > DEFAULT_INLINE_CAP_BYTES:
            return _capped_return(torch, t, nbytes,
                                  total_returned=total_returned,
                                  label=label, acct=acct, spec=spec)
        ret = {"mode": "inline"}
    if ret.get("mode") == "none" and ret.get("hash") is False:
        return {"nbytes": nbytes, "encoding": "none", "returned_bytes": 0,
                "hash": False}, total_returned
    # a slice [off, off + max_bytes) clamped at the buffer's end; the whole-buffer
    # digest keeps its meaning
    sliced = "offset" in ret
    off = _return_offset(ret)
    if sliced:
        why = _offset_refusal(off, elem=t.element_size(), nbytes=nbytes)
        if why:
            raise ValueError(f"{label}.offset {why}")
    _check_return_fits(ret, nbytes, label=label)
    if sliced:
        ret = {k: v for k, v in ret.items() if k != "offset"}
    flat = t.detach().reshape(-1).contiguous()
    data = flat.view(torch.uint8)
    entry = {"nbytes": nbytes}
    hashed = ret.get("hash") is not False
    if not hashed:
        limit = _return_max_bytes(ret)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"{label}.max_bytes must be a positive int")
        # slice on the GPU: a small preview must not transfer or hash a multi-GiB buffer
        data = data[off:off + limit]
        entry["hash"] = False
    mode = ret.get("mode", "inline")       # read once, before any size is converted, as main did
    returns = mode != "none"
    # the bytes the return reads, from its offset on
    returned = data[off:] if hashed and off else data
    # every field the return reads, read once in main's order, with the refusals that read nothing of
    # the output; nothing below reads ret again until the entry's last fields, as main did
    read = _read_return(ret, returned.numel(), mode, label=label) if returns else None
    # every size refusal is decided from the count of bytes kept, before any copy, except where a
    # count_prefixed header names that count: then the header is read first, from the device for a
    # larger output, and from its one copy for an output within one slice
    keep, count = 0, None
    needs_header = returns and read.trim.sizes is not None
    if returns and not needs_header:
        keep, count = _trim_extent(returned.numel(), b"", read.trim)
        _check_return_size(keep, read, total_returned=total_returned, label=label)
    # an output within one slice comes to host once, and that copy serves the digest, a count_prefixed
    # header and the return; a larger one is hashed a slice at a time and only its return is copied
    host = memoryview(data.cpu().numpy()) if data.numel() <= _DIGEST_SLICE_BYTES else None
    returned_host = host[off:] if host is not None and hashed and off else host
    if needs_header:
        keep, count = _device_trim_extent(returned, read.trim, host=returned_host)
        _check_return_size(keep, read, total_returned=total_returned, label=label)
    whole_sha = None
    if hashed:
        whole_sha = entry["sha256"] = (hashlib.sha256(host).hexdigest() if host is not None
                                       else _device_sha256(data))
    if host is not None:
        body = returned_host[:keep]
    else:
        # only the bytes the return carries come to host, never the whole buffer, and none for none.
        # They come in one piece, because _encode_return compresses them whole and the volume store
        # names its file by their sha256 before writing (returns_store.write_return): the host copy
        # is bounded by the returned size, at most _MAX_DECODED_BLOB_BYTES (256 MiB) for a volume or
        # a head return's rest, and the item's inline total (80 MiB) inline.
        body = memoryview(returned[:keep].cpu().numpy()) if keep else memoryview(b"")
    if returns:
        fields, total_returned = _encode_trimmed(body, count, read, total_returned=total_returned,
                                                 label=label, acct=acct)
    else:
        fields = {"returned_bytes": 0, "encoding": "none"}
    entry.update(fields)
    if sliced:
        # buffer[return_offset:return_end] (mode head: the glimpse is its first head_bytes)
        entry["return_offset"] = off
        entry["return_end"] = off + min(returned.numel(), _return_max_bytes(ret))
    if sliced and off > 0:
        # truncated only when the slice stops short of what was asked:
        # min(offset + max_bytes, nbytes), or the buffer's end
        asked_end = (min(off + ret["max_bytes"], nbytes) if "max_bytes" in ret
                     else nbytes)
        if entry["return_end"] < asked_end:
            entry["truncated"] = True
        if whole_sha is not None:
            entry["full_sha256"] = whole_sha
    elif _returned_short(entry, ret, nbytes):
        # a prefix must never look whole (a volume entry's sha256 names its blob)
        entry["truncated"] = True
        if whole_sha is not None:
            entry["full_sha256"] = whole_sha
    elif (entry.get("encoding") == "zlib+b64"
          and entry.get("returned_bytes") == nbytes
          and t.numel() <= SMALL_OUTPUT_VALUES):
        # the whole small buffer came back: its numbers too, within budget
        vals = _head_values(flat, SMALL_OUTPUT_VALUES,
                            unsigned=_declared_unsigned(spec, t.dtype))
        if vals is not None:
            vjson = len(json.dumps(vals))
            if vjson + len(entry["data"]) <= SMALL_OUTPUT_VALUES_BYTES:
                entry["values"] = vals
                acct["wire"] += vjson
    return entry, total_returned


def _returned_short(entry: dict, ret: dict, nbytes: int) -> bool:
    """Whether the bytes an entry carries or makes fetchable stop before the
    content ends: the whole buffer for flat, header plus ``count`` records for
    count_prefixed. Modes none and capped carry no bytes to be short of."""
    if entry.get("encoding") in ("none", "capped"):
        return False
    full = entry.get("full")
    got = (full.get("nbytes") if isinstance(full, dict)
           else entry.get("returned_bytes"))
    if not isinstance(got, int):
        return False
    if ret.get("layout", "flat") == "count_prefixed":
        count = entry.get("count")
        if not isinstance(count, int):
            return False
        want = int(ret.get("header_bytes", 4)) + count * int(ret["record_bytes"])
        return got < min(want, nbytes)
    return got < nbytes


REFERENCE_KEYS = frozenset({"item", "output", "atol", "rtol", "elem", "argmax_row"})


def check_output_reference(ref, *, label: str) -> dict:
    """``outputs[i].reference``, ``{item, output, atol?, rtol?, elem?}``: compare every element of
    this output with outputs[``output``] of the earlier batch item ``item`` as its first run left
    it, in the worker (``compare_tensors``), as the declared ``elem`` when the storage type is another
    (bf16 as int16, u16/u32/u64 as signed). Returns it with both tolerances filled in (1e-5, as an
    expected's). Torch-free: the MCP router runs it at submit time."""
    if not isinstance(ref, dict):
        raise ValueError(f"{label} must be a dict {{item, output, atol?, rtol?}}")
    unknown = sorted(str(k) for k in ref if k not in REFERENCE_KEYS)
    if unknown:
        raise ValueError(f"{label}: unknown keys {unknown}; this worker reads "
                         f"{sorted(REFERENCE_KEYS)}")
    for key in ("item", "output"):
        v = ref.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{label}.{key} must be a non-negative int, got {v!r}")
    if ref.get("elem") is not None and ref["elem"] not in REFERENCE_ELEMS:
        raise ValueError(f"{label}.elem must be one of {sorted(REFERENCE_ELEMS)}, "
                         f"got {ref['elem']!r}")
    check_argmax_row(ref.get("argmax_row"), None, label=label)
    out = dict(ref)
    for key in ("atol", "rtol"):
        v = ref.get(key, 1e-5)
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(v) or v < 0:
            raise ValueError(f"{label}.{key} must be a finite number >= 0, got {v!r}")
        out[key] = float(v)
    return out


#: an expected's keys that say how to judge the output, not which bytes it holds: a seed recipe
#: refuses each of them as an unknown key (seed_patterns.recipe_args)
_EXPECTED_JUDGING_KEYS = ("atol", "rtol", "compare_elem", "argmax_row")


def check_expected_judging(exp: dict, spec, *, label: str) -> None:
    """An expected's ``compare_elem`` and ``argmax_row``, checked torch-free so the router refuses a
    bad one at submit time, before the launch: compare_elem one of ELEM_BYTES and as wide as the
    output's spec says its element is, and argmax_row whole rows of the count the spec states. A
    spec that states neither leaves that part to the worker's compare."""
    elem_bytes, _nbytes = _spec_static_size(spec)
    elem = exp.get("compare_elem")
    if elem is not None:
        if elem not in ELEM_BYTES:
            raise ValueError(f"{label}.compare_elem must be one of {sorted(ELEM_BYTES)}, "
                             f"got {elem!r}")
        if elem_bytes is not None and ELEM_BYTES[elem] != elem_bytes:
            raise ValueError(f"{label}.compare_elem {elem} is {ELEM_BYTES[elem]} bytes an element, "
                             f"and the output's spec {spec!r} holds {elem_bytes}")
    check_argmax_row(exp.get("argmax_row"), _spec_static_count(spec), label=label)


def _spec_static_count(spec) -> "int | None":
    """The element count a spec states on its own (:func:`_spec_static_size`), else None."""
    elem_bytes, nbytes = _spec_static_size(spec)
    return nbytes // elem_bytes if nbytes is not None and elem_bytes else None


def _expected_bytes(exp_spec: dict, *, nbytes: int, label: str) -> bytes:
    """Expected bytes in any form a seed takes, so a multi-MiB expected array
    need not ride the request leg."""
    spec = {k: v for k, v in exp_spec.items() if k not in _EXPECTED_JUDGING_KEYS}
    if spec.get("pattern") is not None and spec.get("fill") is None:
        # An expected's seed echo is never sent, so a pattern's bytes are hashed only to check
        # a digest it carries, not on every Run (about 1 s of SHA-256 per 2 GiB).
        from kerneltools import seed_patterns
        return seed_patterns.expand(spec, nbytes=nbytes, label=label)
    if spec.get("file") is not None or spec.get("pattern") is not None:
        raw, _echo = _seed_raw_bytes(spec, nbytes=nbytes, label=label)
        return raw if raw is not None else b"\0" * nbytes
    return _decode_blob(exp_spec, label=label)


def _compare_output(torch, actual, expected_raw: bytes, *, atol: float,
                    rtol: float, label: str, exp_spec: "dict | None" = None) -> dict:
    """Worker-side tolerance compare with compact stats; ULP analysis happens
    host-side on the returned bytes. The expected's ``compare_elem`` (bf16 riding int16 storage,
    say; capability ``run_cubin_compare_elem``) and ``argmax_row`` (``run_cubin_compare_summary``)
    reach :func:`compare_tensors`. Its ``elem`` is only its pattern's element, in any width and
    spelling a seed takes, so it never changes how the output is judged."""
    spec = exp_spec or {}
    elem, row = spec.get("compare_elem"), spec.get("argmax_row")
    if elem is not None and elem not in ELEM_BYTES:
        raise ValueError(f"{label}.compare_elem must be one of {sorted(ELEM_BYTES)}, got {elem!r}")
    exp = _seed_tensor_like(torch, actual, expected_raw, label=label)
    try:
        # rows that do not divide the buffer are said beside the verdict, which stands (compare_tensors)
        return compare_tensors(torch, actual, exp, atol=atol, rtol=rtol, elem=elem,
                               argmax_row=check_argmax_row(row, None, label=label))
    finally:
        zero_cuda_tensors(torch, [exp], sync=True)


def check_argmax_row(row, numel: "int | None", *, label: str) -> "int | None":
    """An ``argmax_row`` (elements per row, so each row's argmax is compared, as an LLM's logits
    are), or None. Torch-free: the router runs it with no element count (``numel`` None)."""
    if row is None:
        return None
    if isinstance(row, bool) or not isinstance(row, int) or row < 1:
        raise ValueError(f"{label}.argmax_row must be a whole number of elements per row >= 1, "
                         f"got {row!r}")
    if numel is not None and numel % row:
        raise ValueError(f"{label}.argmax_row {row} does not divide the buffer's {numel} "
                         "elements into whole rows")
    return row


# Elements judged at a time: about 70 bytes of float64 temporaries each, so
# about 1 GiB however large the output.
_COMPARE_SLICE_ELEMS = 16 << 20


#: a declared element the wire stores in another type of its width: compared as itself
_UNSIGNED_BITS = {"u16": 16, "u32": 32, "u64": 64}
_ELEM_AS = {"bf16": "bfloat16", "f16": "float16", "f32": "float32", "f64": "float64",
            "i8": "int8", "u8": "uint8", "i16": "int16", "i32": "int32", "i64": "int64"}
ELEM_BYTES = {"f32": 4, "f64": 8, "f16": 2, "bf16": 2, "i8": 1, "u8": 1, "i16": 2, "u16": 2,
              "i32": 4, "u32": 4, "i64": 8, "u64": 8}
REFERENCE_ELEMS = frozenset(ELEM_BYTES)
_BITS_INT = {1: "int8", 2: "int16", 4: "int32", 8: "int64"}


# The first use of compare_tensors' GPU kernels is slow where torch has no SASS built for exactly
# the GPU. torch 2.12.1+cu132 ships sm_75, sm_80, sm_86, sm_90, sm_100 and sm_120, so B300
# (sm_103) runs the sm_100 SASS and L4 (sm_89) the sm_86. In fresh B300 containers of an image
# built as GPU_IMAGE is (CUDA 13.3 devel base, host driver 610.57.04), the warm-up below took 0.40
# to 1.14 s, median 0.85 s over 11 containers, about 0.68 s of it the float32 step; on L4 it took
# 0.34 to 0.84 s (both 2026-11-18). The 10.8 s compare_tensors' first call took in a fresh B300
# container on 2026-10-30 did not recur; its later calls took 2.5 ms for 262,144 elements. A warm
# container runs them once on a thread of their own (warm_compare_kernels) between two calls: the
# first call's end starts it, and a call that comes while it runs waits for it, so it never runs
# beside a call's timed work (arm_compare_kernels). The cost so moves from the first call to a
# second one that comes within about 1 s of the first call's end, which waits for most of it
# (wait_compare_kernels). Until it is done a buffer of up to _CPU_COMPARE_MAX_ELEMS is judged on
# the CPU by this same function.
# Set when comparisons should go straight to the GPU. A single-use container never
# runs the background warm-up.
_GPU_COMPARE_READY = threading.Event()
# Until then a larger buffer is judged on the GPU, which loads the kernels that compare launches:
# a first compare of 17.8M elements took 1.15 s on B300, against 0.06 to 0.29 s once loaded
#, so the load costs about 0.9 to 1.1 s. On the build box's CPU, standing in for Modal's
# default CPU share (TrustedGpu asks for no CPU), _judge took 0.16 s for 1M float32 elements,
# 1.19 s for 4M, 2.22 s for 8M and 4.46 s for 16M on one thread, and 0.75 s for 4M on four
# (2026-11-19, a shared host), so the CPU's cost meets the GPU's load at about 4M. The cap was 16M
# when the first compile took 10.8 s. The load is paid once per container and the CPU's cost once
# per compare, so a first call with many compares near the cap pays more on the CPU.
_CPU_COMPARE_MAX_ELEMS = 4 << 20
# Even with exact sm_120 SASS, the first 65,536-float comparison took 9–15 s
# on fresh RTX PRO 6000 workers. Use the same CPU judge for small outputs until
# a larger comparison pays for GPU initialization. The pair of host copies
# takes at most 4 MiB, even for 64-bit elements.
_PERSONAL_COLD_COMPARE_ELEMS = 1 << 18
_NO_EXACT_SASS: dict = {}
# whether a warm start armed the compile, when it started (time.monotonic), whether a call gave
# up waiting for it (wait_compare_kernels), and whether this container then asked Modal to stop it
# (note_stop_asked)
_COMPARE_WARMUP = {"armed": False, "started_at": None, "timed_out": False, "stop_asked": False}
_COMPARE_WARMUP_LOCK = threading.Lock()


def _no_exact_sass(torch) -> bool:
    """Whether torch ships no SASS built for exactly this process's GPU (cached; False when it
    cannot tell). Such a GPU runs the SASS of an older arch of its major (L4's sm_89 runs sm_86,
    B300's sm_103 runs sm_100), or PTX compiled on first use, and the compare kernels' first use
    was measured slow on both (above), so a warm container runs it ahead."""
    if "v" not in _NO_EXACT_SASS:
        try:
            maj, mnr = torch.cuda.get_device_capability(0)
            _NO_EXACT_SASS["v"] = f"sm_{maj}{mnr}" not in torch.cuda.get_arch_list()
        except Exception:  # noqa: BLE001 - no device: the GPU path never runs
            _NO_EXACT_SASS["v"] = False
    return _NO_EXACT_SASS["v"]


def warm_compare_kernels(torch) -> bool:
    """Run compare_tensors' GPU kernels once in the background when torch has no SASS built for
    exactly this GPU; True when it started. Never raises: a warm-up that fails, or whose thread
    cannot start, leaves the GPU path as it was, and the compares load what they launch."""
    if not _no_exact_sass(torch):
        _GPU_COMPARE_READY.set()
        return False

    def run():
        try:
            for dt, elem in (("float32", None), ("float16", None), ("int16", "bf16"),
                             ("float64", None), ("int64", None), ("int32", None),
                             ("int16", None), ("int8", None), ("uint8", None),
                             ("int16", "u16"), ("int32", "u32"), ("int64", "u64")):
                a = torch.zeros(4, dtype=getattr(torch, dt), device="cuda")
                _judge(torch, a, a.clone(), atol=1e-5, rtol=1e-5, elem=elem)
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001 - the compare then compiles them itself
            pass
        finally:
            _GPU_COMPARE_READY.set()
    try:
        threading.Thread(target=run, name="kbox-compare-warm", daemon=True).start()
    except RuntimeError:            # no thread to be had: as a failed compile
        _GPU_COMPARE_READY.set()
        return False
    return True


def _personal_worker() -> bool:
    return distribution.SOURCE_DISTRIBUTION and in_modal_container()


def arm_compare_kernels(torch) -> None:
    """A warm container's start, where torch has no SASS built for exactly this GPU:
    warm_compare_kernels starts as the container's first call ends (start_compare_kernels), rather
    than in the start itself, and a call that comes while it runs waits for it
    (wait_compare_kernels). The compile then runs beside neither the start's own CUDA work, nor
    the first input's worker start, arenas and launch, nor any call's timed work; and a container
    started by a boot input (an empty batch) still compiles while it waits for its first batch.
    Compares before the compile is done are judged as they were while it ran from the start: on
    the CPU up to the cap, and above it on the GPU, where torch loads each kernel the compare
    launches before running it. With SASS for exactly this GPU there, nothing is
    warmed. A personal Modal worker can defer GPU initialization for small compares."""
    if not _no_exact_sass(torch):
        if not _personal_worker():
            _GPU_COMPARE_READY.set()
        return
    with _COMPARE_WARMUP_LOCK:
        _COMPARE_WARMUP["armed"] = True


def start_compare_kernels(torch) -> None:
    """Start the armed compile, once: a no-op unless arm_compare_kernels armed it."""
    with _COMPARE_WARMUP_LOCK:
        if not _COMPARE_WARMUP["armed"] or _COMPARE_WARMUP["started_at"] is not None:
            return
        _COMPARE_WARMUP["started_at"] = time.monotonic()
    warm_compare_kernels(torch)


# a compile still running this long after it started is stuck (it took 0.40 to 1.14 s on B300)
_COMPARE_WARMUP_WAIT_S = 30.0


def wait_compare_kernels() -> "dict | None":
    """Before a call runs: wait for a compile still running, so the call never runs beside it ->
    the call's stamps, or None when no compile was running. A call that comes within about 1 s of
    the first call's end waits for most of the compile, and says how long in
    compare_compile_wait_s. A compile still running _COMPARE_WARMUP_WAIT_S after it started is
    stuck, as a commit can wedge (modal_sandbox._wait_for_commits_behind): the call that finds
    that stamps compare_compile_wait_s "timeout", and it and every later call run without waiting
    and say its age in compare_compile_stuck.age_s. While the compile stays stuck, their compares
    of up to _CPU_COMPARE_MAX_ELEMS run on the CPU and larger ones fail (compare_tensors), so no
    compare kernel of theirs runs on the GPU beside it. The caller then asks for the container's
    stop. The known limit: a buffer's copy to the CPU can still wait behind a compile stuck in a
    hung GPU kernel, and then the call waits with it."""
    with _COMPARE_WARMUP_LOCK:
        started_at, timed_out = _COMPARE_WARMUP["started_at"], _COMPARE_WARMUP["timed_out"]
    if started_at is None or _GPU_COMPARE_READY.is_set():
        return None
    stamps = {}
    if not timed_out:
        t0 = time.monotonic()
        if _GPU_COMPARE_READY.wait(max(0.0, started_at + _COMPARE_WARMUP_WAIT_S - t0)):
            return {"compare_compile_wait_s": round(time.monotonic() - t0, 3)}
        with _COMPARE_WARMUP_LOCK:
            _COMPARE_WARMUP["timed_out"] = True
        stamps["compare_compile_wait_s"] = "timeout"
    # nested: the compile's age, not a time this call spent
    stamps["compare_compile_stuck"] = {"age_s": round(time.monotonic() - started_at, 3)}
    return stamps


def compare_tensors(torch, actual, exp, *, atol: float, rtol: float,
                    elem: "str | None" = None, argmax_row: "int | None" = None) -> dict:
    """Every element of ``actual`` against ``exp`` (one shape, on one device),
    the one definition of "close" an expected output and a batch reference
    (``outputs[].reference``) share: ``|got - want| <= atol + rtol * |want|``,
    NaN only against NaN, an infinity only against the same infinity, and
    integers exactly (any unequal pair past 2**52 fails). ``elem`` is the
    declared element when the storage type is another (bf16 travels as int16,
    u16/u32/u64 as signed). Judged in slices, so the temporaries stay small
    however large the output.

    One field can depend on the device that judges: when more elements tie
    at the cut of ``worst`` than it has room for, torch.topk picks which of
    them it lists, and its CPU and GPU kernels may pick differently. So a
    buffer judged on the CPU (before the compare compile has run, or beside
    a stuck one) and the same buffer judged on the GPU can list different
    tied elements; every count and maximum is the same.

    ``rms_err`` is the root mean square of the finite differences (None when no difference is
    finite), and with ``argmax_row`` (a whole number of elements per row) ``argmax_match``
    compares each row's argmax, as a model's logits are judged: {row, rows, matched, mismatched
    (at most 3 {row, got, want})}, or {row, error} beside the verdict, which stands, when the
    rows do not divide the buffer. So a verdict needs no readback of the buffer at all."""
    cold = actual.is_cuda and not _GPU_COMPARE_READY.is_set()
    first_device_compare = False
    if cold and _no_exact_sass(torch):
        if actual.numel() <= _CPU_COMPARE_MAX_ELEMS:
            actual, exp = actual.cpu(), exp.cpu()
        elif _COMPARE_WARMUP["timed_out"]:
            stopping = _COMPARE_WARMUP.get("stop_asked") is True
            # at most 217 characters with a 9-digit count, so that all of it survives
            # reference_compares' cut of its entry's error, a 66-character prefix included, at 300
            exc = CompareCompileStuck(
                f"this {actual.numel()}-element buffer was not compared"
                + (", so run it again: the compare kernels' compile is stuck, and this container "
                   "has asked Modal to stop it. " if stopping else
                   ": the compare kernels' compile is stuck, and this container's request to stop "
                   "failed, so a run sent again may land here. ")
                + f"Until then the CPU judges at most {_CPU_COMPARE_MAX_ELEMS} elements")
            exc.kbox_retryable = stopping
            raise exc
    elif cold and _personal_worker():
        if actual.numel() <= _PERSONAL_COLD_COMPARE_ELEMS:
            actual, exp = actual.cpu(), exp.cpu()
        else:
            first_device_compare = True
    out = _judge(torch, actual, exp, atol=atol, rtol=rtol, elem=elem)
    if argmax_row is not None:
        numel = int(actual.numel())
        out["argmax_match"] = (
            _argmax_match(torch, actual, exp, argmax_row, elem=elem) if numel % argmax_row == 0
            else {"row": argmax_row, "error": f"argmax_row {argmax_row} does not divide the "
                                              f"buffer's {numel} elements into whole rows"})
    if first_device_compare:
        _GPU_COMPARE_READY.set()
    return out


def _argmax_match(torch, actual, exp, row: int, *, elem) -> dict:
    """Each ``row``-element row's argmax in ``actual`` against ``exp``'s (``row`` divides both),
    reading at most _COMPARE_SLICE_ELEMS elements of a side at a time however long a row is: a
    slice of whole rows, or of one row too long for a slice (:func:`_long_row_argmax`). Compared
    as the declared ``elem`` (:func:`_argmax_ordered`). A NaN counts as a row's largest value, on
    both sides alike (torch.argmax)."""
    a_all, e_all = _argmax_storage(torch, actual, elem), _argmax_storage(torch, exp, elem)
    unsigned = elem in _UNSIGNED_BITS
    rows = int(a_all.numel()) // row
    matched, mismatched = 0, []
    if row <= _COMPARE_SLICE_ELEMS:
        step = _COMPARE_SLICE_ELEMS // row
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            got, want = (torch.argmax(_argmax_ordered(torch, t[r0 * row:r1 * row], unsigned)
                                      .reshape(r1 - r0, row), dim=1) for t in (a_all, e_all))
            same = got == want
            matched += int(same.sum())
            if len(mismatched) < 3:
                for i in torch.nonzero(~same).reshape(-1)[:3 - len(mismatched)].cpu().tolist():
                    mismatched.append({"row": r0 + int(i), "got": int(got[i]), "want": int(want[i])})
    else:
        for r in range(rows):
            got, want = (_long_row_argmax(torch, t[r * row:(r + 1) * row], unsigned)
                         for t in (a_all, e_all))
            if got == want:
                matched += 1
            elif len(mismatched) < 3:
                mismatched.append({"row": r, "got": got, "want": want})
    return {"row": row, "rows": rows, "matched": matched, "mismatched": mismatched}


def _argmax_storage(torch, t, elem):
    """``t`` flat, viewed as the declared ``elem`` where storage is another type (bf16 as int16), and
    an unsigned u16/u32/u64 as the signed integer of its width, whatever the storage's type."""
    t = t.detach().reshape(-1)
    if elem in _ELEM_AS:
        return t.view(getattr(torch, _ELEM_AS[elem]))
    if elem in _UNSIGNED_BITS:
        return t.view(getattr(torch, _BITS_INT[_UNSIGNED_BITS[elem] // 8]))
    return t


def _argmax_ordered(torch, s, unsigned: bool):
    """A slice whose argmax is its values' argmax: an unsigned one (held signed, as
    :func:`_argmax_storage` views it) with its sign bit flipped, which orders it as unsigned in
    a copy of the slice's own width."""
    return s ^ torch.iinfo(s.dtype).min if unsigned else s


def _long_row_argmax(torch, flat, unsigned: bool) -> int:
    """torch.argmax of one row longer than a slice, a slice at a time: a running maximum and its
    index, the first one kept on a tie and a NaN taken as the largest, as torch.argmax takes them."""
    best = best_at = None
    for lo in range(0, int(flat.numel()), _COMPARE_SLICE_ELEMS):
        s = _argmax_ordered(torch, flat[lo:lo + _COMPARE_SLICE_ELEMS], unsigned)
        at = int(torch.argmax(s))
        v = s[at].item()
        if best_at is None or _argmax_beats(v, best):
            best, best_at = v, lo + at
    return best_at


def _argmax_beats(v, best) -> bool:
    """Whether a later slice's maximum ``v`` replaces the running ``best``, as torch.argmax would
    choose between them: a larger value, or a NaN over a number; never a tie."""
    if isinstance(best, float) and math.isnan(best):
        return False
    return (isinstance(v, float) and math.isnan(v)) or v > best


def note_stop_asked(asked: bool) -> None:
    """Whether this container has asked Modal to stop it beside a stuck compile
    (modal_sandbox._wait_for_compare_compile), as each call that finds it stuck learns it."""
    with _COMPARE_WARMUP_LOCK:
        _COMPARE_WARMUP["stop_asked"] = bool(asked)


class CompareCompileStuck(RuntimeError):
    """A compare above the CPU cap while the compare compile is stuck (wait_compare_kernels).
    Nothing is wrong with the kernel or its session, so once this container has asked Modal to
    stop it, a run sent again goes to another container and compares: the raise then sets
    kbox_retryable, which the envelope reads (_worker_ipc.infra_error_fields)."""

    kbox_error_code = "compare_compile_stuck"
    kbox_retryable = False


def _rtol_part(torch, rtol: float, e64):
    """rtol*|ref|, 0 at a zero reference: an infinite rtol there would make the bound inf*0 =
    NaN, which fails nothing, so a difference beyond atol passed."""
    return torch.where(e64 != 0, rtol * e64.abs(), torch.zeros_like(e64))


def _judge(torch, actual, exp, *, atol: float, rtol: float, elem) -> dict:
    """compare_tensors on the device the tensors are on."""
    if not (atol >= 0 and rtol >= 0):
        # a NaN bound fails no element; allclose refused it, and so does this
        raise ValueError(f"atol and rtol must be numbers >= 0, got atol={atol!r}, rtol={rtol!r}")
    bits_view = getattr(torch, _BITS_INT[actual.element_size()])
    a_bits, e_bits = actual.detach().reshape(-1).view(bits_view), exp.detach().reshape(-1).view(bits_view)
    if elem is not None and ELEM_BYTES[elem] != actual.element_size():
        raise ValueError(f"a {elem} buffer is {ELEM_BYTES[elem]} bytes an element, and this one "
                         f"holds {actual.element_size()}")
    if elem in _ELEM_AS:
        as_ = getattr(torch, _ELEM_AS[elem])
        actual, exp = actual.view(as_), exp.view(as_)
    ubits = _UNSIGNED_BITS.get(elem or "")
    is_int = (not actual.dtype.is_floating_point
              and not actual.dtype.is_complex)
    a_all, e_all = actual.detach().reshape(-1), exp.detach().reshape(-1)
    numel = int(a_all.numel())
    n_fail = n_diff = n_bits = unbounded = 0
    inexact_int = False
    max_abs_int = 0
    nan_a = nan_e = inf_a = inf_e = nan_mismatch = nonfinite_mismatch = 0
    zero_ref = 0                            # elements that differ from a zero reference
    max_abs = max_rel = 0.0
    # rms_err: the finite differences' sum of squares, scale**2 * ssq (_add_squares), and count
    scale, ssq, n_fin = 0.0, 0.0, 0
    max_abs_index = max_rel_index = None
    fail_picks: list = []
    ne_picks: list = []
    cands: list = []                        # (abs_diff, index)
    for lo in range(0, numel, _COMPARE_SLICE_ELEMS):
        a_s = a_all[lo:lo + _COMPARE_SLICE_ELEMS]
        e_s = e_all[lo:lo + _COMPARE_SLICE_ELEMS]
        n_bits += int((a_bits[lo:lo + _COMPARE_SLICE_ELEMS]
                       != e_bits[lo:lo + _COMPARE_SLICE_ELEMS]).sum())
        if is_int:
            # float64 loses distinct large ints and int64 subtraction overflows:
            # the exact ne-mask decides, and any unequal pair past 2^52 fails
            # conservatively since its tolerance cannot be judged honestly.
            ai = a_s.long()
            ei = e_s.long()
            if ubits is not None and ubits < 64:
                ai, ei = ai & ((1 << ubits) - 1), ei & ((1 << ubits) - 1)
            ne = ai != ei
            a64 = ai.double()
            e64 = ei.double()
            diff64 = (a64 - e64).abs()
            huge = (a64.abs() > 2.0 ** 52) | (e64.abs() > 2.0 ** 52)
            if ubits == 64:
                huge |= (ai < 0) | (ei < 0)       # past 2**63, stored as negative int64
            thresh64 = atol + _rtol_part(torch, rtol, e64)
            fail_mask = (diff64 > thresh64) | (ne & huge)
            fin_diff = torch.where(ne & huge & (diff64 == 0),
                                   torch.ones_like(diff64), diff64)
            # relative error over nonzero references only, as the serve's window compare; a
            # difference from a zero reference has no share and is counted in zero_ref_diffs
            nz = e64 != 0
            rel = torch.where(nz, fin_diff / torch.where(nz, e64.abs(), torch.ones_like(e64)),
                              torch.zeros_like(fin_diff))
            zero_ref += int((ne & ~nz).sum())
            # exact below 2**52, where neither the int64 difference nor its double rounds
            if bool((ne & huge).any()):
                inexact_int = True
            small = torch.where(huge, torch.zeros_like(ai), (ai - ei).abs())
            if small.numel():
                max_abs_int = max(max_abs_int, int(small.max()))
            n_fin += int(fin_diff.numel())
        else:
            a64 = a_s.double()
            e64 = e_s.double()
            diff = (a64 - e64).abs()
            finite = torch.isfinite(diff)
            fin_diff = torch.where(finite, diff, torch.zeros_like(diff))
            n_fin += int(finite.sum())
            # relative error over nonzero references only, in float64 so a float32 subnormal
            # reference keeps its value; a difference from a zero reference is counted apart
            nz = e64 != 0
            # a share that overflows (a tiny float64 reference) reads as the largest double, as
            # in the serve's verdict._rel, because strict JSON has no inf
            share = diff / torch.where(nz, e64.abs(), torch.ones_like(e64))
            rel = torch.where(finite & nz, share.clamp(max=_MAX_SHARE), torch.zeros_like(diff))
            zero_ref += int((finite & ~nz & (diff > 0)).sum())
            a_nan, e_nan = torch.isnan(a64), torch.isnan(e64)
            a_inf, e_inf = torch.isinf(a64), torch.isinf(e64)
            nan_a += int(a_nan.sum())
            nan_e += int(e_nan.sum())
            inf_a += int(a_inf.sum())
            inf_e += int(e_inf.sum())
            nan_mismatch += int((a_nan ^ e_nan).sum())
            # every finiteness-class disagreement fails (two infinities of one sign
            # are equal); zeroed non-finite diffs are for the stats only
            nf_bad = ((a_nan ^ e_nan) | (a_inf ^ e_inf) | (a_inf & e_inf & (a64 != e64)))
            nonfinite_mismatch += int(nf_bad.sum())
            thresh = atol + _rtol_part(torch, rtol, e64)
            both = ~(a_nan | e_nan | a_inf | e_inf)
            viol = torch.where(both, diff - thresh, torch.zeros_like(diff))
            # two finite values whose difference overflows are beyond any bound, an
            # overflowed one included, as the serve's window compare (verdict._beyond_tol)
            fail_mask = (viol > 0) | nf_bad | (both & ~finite)
            # failures whose difference is not a finite number: the stats above zero them
            unbounded += int((fail_mask & ~finite).sum())
            ne = ~((a64 == e64) | (a_nan & e_nan))
        n_fail += int(fail_mask.sum())
        n_diff += int(ne.sum())
        if fin_diff.numel():
            m, at = torch.max(fin_diff, 0)
            if max_abs_index is None or float(m) > max_abs:
                max_abs, max_abs_index = float(m), lo + int(at)
            scale, ssq = _add_squares(fin_diff, float(m), scale, ssq)
            m, at = torch.max(rel, 0)
            if max_rel_index is None or float(m) > max_rel:
                max_rel, max_rel_index = float(m), lo + int(at)
        # the first 3 elements beyond tolerance (or that differ at all), in index order
        if len(fail_picks) < 3:
            fail_picks += [lo + i for i in torch.nonzero(fail_mask).reshape(-1)[
                :3 - len(fail_picks)].cpu().tolist()]
        if not fail_picks and len(ne_picks) < 3:
            ne_picks += [lo + i for i in torch.nonzero(ne).reshape(-1)[
                :3 - len(ne_picks)].cpu().tolist()]
        if fin_diff.numel():
            vals, idx = torch.topk(fin_diff, min(_WORST_K, fin_diff.numel()))
            cands += [(v, lo + i) for v, i in zip(vals.cpu().tolist(), idx.cpu().tolist())]
    # allclose and torch.equal said the same from these counts at twice the cost (on a GPU
    # torch has no SASS built for exactly, each of their kernels was slow on first use too)
    ok = n_fail == 0
    exact = actual.dtype == exp.dtype and n_diff == 0 and (is_int or nan_a == 0)
    first = []
    for i in (fail_picks or ne_picks)[:3]:
        g = _value_at(a_all, i, is_int, ubits)
        w = _value_at(e_all, i, is_int, ubits)
        if is_int:
            # exact integers: float64 would print 2**60 and 2**60+1 as equal
            ad = float(abs(g - w))
            if g != w and ad == 0.0:
                ad = 1.0
        else:
            ad = abs(g - w)
        first.append({"index": int(i), "got": g, "want": w, "abs_diff": ad})
    worst = []
    for v, i in sorted(cands, key=lambda c: (-c[0], c[1]))[:_WORST_K]:
        if v <= 0 and worst:
            break
        worst.append({"index": int(i), "abs_diff": v, "got": _value_at(a_all, i, is_int, ubits),
                      "want": _value_at(e_all, i, is_int, ubits)})
    return {
        "ok": ok,
        "exact": exact,
        "atol": atol,
        "rtol": rtol,
        "max_abs": max_abs,
        # |got - want| / |want| over nonzero references; zero_ref_diffs counts the elements that
        # differ from a zero reference, and a max_rel limit needs both to agree
        "max_rel": max_rel,
        "zero_ref_diffs": zero_ref,
        # the root mean square of every finite difference (non-finite pairs are counted above);
        # None when there is none
        "rms_err": scale * math.sqrt(ssq / n_fin) if n_fin else None,
        # where each maximum is; None when nothing differs
        "max_abs_index": max_abs_index if max_abs > 0 else None,
        "max_rel_index": max_rel_index if max_rel > 0 else None,
        "failed_elements": n_fail,
        "n_diff": n_diff,
        # elements whose bytes differ (signed zeros and NaN payloads too)
        "bits_diff": n_bits,
        # failing elements with a NaN or infinite difference (max_abs leaves them out)
        "unbounded": unbounded,
        # an integer buffer's exact max |got - want|; None when a pair past 2**52 differs
        **({"max_abs_int": None if inexact_int else max_abs_int} if is_int else {}),
        "first": first,
        "numel": numel,
        "dtype_class": "int" if is_int else "float",
        "nan": {"actual": nan_a, "expected": nan_e, "mismatch": nan_mismatch},
        "inf": {"actual": inf_a, "expected": inf_e},
        "nonfinite_mismatch": nonfinite_mismatch,
        "worst": worst,
    }


def _add_squares(diffs, top: float, scale: float, ssq: float) -> tuple:
    """``(scale, ssq)`` with the squares of ``diffs`` (finite, >= 0, the largest ``top``) added,
    where ``scale**2 * ssq`` is the running sum of squares. Each slice is divided by its own
    largest difference before squaring, so the sum never overflows: a plain float64 sum of squares
    is infinite once a difference passes about 1.3e154, while max_abs stays finite."""
    if top <= 0:
        return scale, ssq
    q = diffs / top
    part = float(q.mul_(q).sum())
    if top > scale:
        return top, ssq * (scale / top) ** 2 + part
    return scale, ssq + part * (top / scale) ** 2


def _value_at(flat, i: int, is_int: bool, ubits: "int | None" = None):
    """One element as JSON's number: an exact int for an integer buffer, unsigned when its
    declared element is (it travels as signed)."""
    if not is_int:
        return float(flat[i].double())
    v = int(flat[i].long())
    return v + (1 << ubits) if ubits and v < 0 else v
