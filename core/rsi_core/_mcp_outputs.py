"""Run outputs against what the request asked for: a server-cut prefix is marked and warned
about, and fetch_output returns one output's verified bytes."""
from __future__ import annotations

import hashlib
import sys
import threading
from typing import Optional, Tuple

from .wire import decode_bytes as _decode_bytes


# Compare returned/fetchable output bytes with request bounds; warn and mark unsolicited prefixes, then refuse them only in fetch_output.
_RESULT_TOOLS = frozenset({"run_cubin", "run_cubin_batch", "batch_result"})


# Server volume cap used only to explain the refusal remedy.
RETURN_BLOB_CAP_BYTES = 256 * 1024 * 1024


_submitted_lock = threading.Lock()


_submitted: dict = {}                 # submission_id -> per-item policies


_SUBMITTED_MAX = 256


_FETCH_OUTPUT_CHUNK = 4 * 1024 * 1024  # fetch_blob's per-call ceiling


def _output_policy(o) -> tuple:
    ret = o.get("return") if isinstance(o, dict) else None
    if not isinstance(ret, dict):
        return ("flat", False, 4, None)   # no return: inline whole, or capped
    return (ret.get("layout", "flat"), "max_bytes" in ret,
            ret.get("header_bytes", 4), ret.get("record_bytes"))


def _int_or(v, default: int) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) else default


def _content_bytes(e: dict, pol) -> Optional[int]:
    n = e.get("nbytes")
    if not isinstance(n, int) or isinstance(n, bool):
        return None
    layout = pol[0] if pol else ("count_prefixed" if "count" in e else "flat")
    if layout == "flat":
        return n
    count = e.get("count")
    hb, rb = (pol[2], pol[3]) if pol else (None, None)
    if not all(isinstance(v, int) and not isinstance(v, bool)
               for v in (count, hb, rb)):
        return None
    return min(hb + count * rb, n)


def _request_policies(tool: str, args) -> Optional[list]:
    if tool == "batch_result":
        sid = args.get("submission_id") if isinstance(args, dict) else None
        with _submitted_lock:
            return _submitted.get(sid)
    if tool == "run_cubin":
        items = [args]
    else:
        items = args.get("items") if isinstance(args, dict) else None
    if not isinstance(items, list):
        return None
    out = []
    for it in items:
        outs = it.get("outputs") if isinstance(it, dict) else None
        out.append([_output_policy(o) for o in outs]
                   if isinstance(outs, list) else None)
    return out


def _entry_bytes(e: dict) -> Optional[int]:
    if e.get("encoding") in (None, "none", "capped"):
        return None
    full = e.get("full")
    got = full.get("nbytes") if isinstance(full, dict) else e.get("returned_bytes")
    return got if isinstance(got, int) and not isinstance(got, bool) else None


def _flag_short_outputs(tool: str, args, result) -> None:
    if tool == "submit_cubin_batch":
        sid = result.get("submission_id") if isinstance(result, dict) else None
        pol = _request_policies(tool, args)
        if isinstance(sid, str) and pol is not None:
            with _submitted_lock:
                _submitted[sid] = pol
                while len(_submitted) > _SUBMITTED_MAX:
                    _submitted.pop(next(iter(_submitted)))
        return
    if tool not in _RESULT_TOOLS or not isinstance(result, dict):
        return
    results = [result] if tool == "run_cubin" else result.get("results")
    if not isinstance(results, list):
        return
    policies = _request_policies(tool, args)
    # batch_result's selected view (item, fields) names each row's own item. A job with
    # one result (a run_cubin that went pending) is never checked, as its whole view is not.
    selected = isinstance(result.get("selected"), dict)
    if selected and result["selected"].get("source") == "result":
        return
    for i, r in enumerate(results):
        if not isinstance(r, dict):
            continue
        at = r.get("item") if selected else i
        if not isinstance(at, int) or isinstance(at, bool):
            continue
        pre = f"results[{i}]." if tool != "run_cubin" else ""
        groups = [(pre + "outputs", r.get("outputs"))]
        salvage = r.get("salvage")
        if isinstance(salvage, dict):
            for s, snap in enumerate(salvage.get("snapshots") or []):
                if isinstance(snap, dict):
                    groups.append((f"{pre}salvage.snapshots[{s}].outputs",
                                   snap.get("outputs")))
        item = policies[at] if policies is not None and 0 <= at < len(policies) else None
        for label, outs in groups:
            if isinstance(outs, list):
                _flag_entries(tool, label, outs, item)


def _flag_entries(tool: str, label: str, outs: list, item) -> None:
    for j, e in enumerate(outs):
        if not isinstance(e, dict):
            continue
        k = e.get("index", j)
        k = k if isinstance(k, int) and not isinstance(k, bool) else j
        pol = item[k] if item is not None and 0 <= k < len(item) else None
        want, got = _content_bytes(e, pol), _entry_bytes(e)
        if _int_or(e.get("return_offset"), 0) > 0:
            # Only the server knows a return.offset slice's requested end; trust its truncation marker.
            if e.get("truncated") is not True or got is None \
                    or (pol is not None and pol[1]):
                continue
        elif want is None or got is None or got >= want:
            continue
        e["truncated"] = True
        if pol is not None and pol[1]:
            continue                       # the caller asked for a prefix
        n = e["nbytes"]
        fix = (f"outputs[{k}].return.max_bytes = {n} (with mode 'volume')"
               if n <= RETURN_BLOB_CAP_BYTES else
               f"split outputs[{k}]: a volume return carries at most "
               f"{RETURN_BLOB_CAP_BYTES} bytes")
        sys.stderr.write(
            f"rsi_core.mcp: WARNING {tool} {label}[{k}] came back TRUNCATED: "
            f"{got} of {want} bytes ({e.get('encoding')}) and the request "
            f"named no max_bytes, so this is the server's default cut, not "
            f"the whole content (entry marked truncated: true). Fix: {fix}\n")
        sys.stderr.flush()


def _check_run_outputs(tool: str, args, result) -> None:
    try:
        _flag_short_outputs(tool, args, result)
    except Exception as exc:                       # noqa: BLE001
        sys.stderr.write(f"rsi_core.mcp: WARNING could not check the {tool} "
                         f"outputs for truncation ({type(exc).__name__}: "
                         f"{exc}); compare returned_bytes with nbytes\n")


def fetch_output(entry: dict, *, allow_prefix: bool = False,
                 delete_after: bool = False,
                 timeout_s: Optional[float] = None,
                 config: Optional[Tuple[str, str]] = None) -> bytes:
    """The verified bytes of one run_cubin output entry (inline, or paged home and sha-checked). A
    prefix is refused unless allow_prefix; the fix is return.max_bytes = nbytes."""
    from .mcp import KboxMcpError, call
    if not isinstance(entry, dict):
        raise TypeError("fetch_output takes one output entry (a dict)")
    enc = entry.get("encoding")
    n = entry.get("nbytes")
    got = _entry_bytes(entry)
    if got is None:
        raise KboxMcpError(
            "mcp-tool", f"this output entry carries no bytes (encoding "
            f"{enc!r}): ask for outputs[i].return = {{'mode': 'volume'}}")
    off = _int_or(entry.get("return_offset"), 0)
    if off > 0:
        end = entry.get("return_end")
        if _int_or(end, -1) - off != got:
            raise KboxMcpError(
                "mcp-tool", f"this slice entry says return_offset {off} and "
                f"return_end {end!r} but carries {got} bytes")
        if entry.get("truncated") is True and not allow_prefix:
            raise KboxMcpError(
                "mcp-tool", f"this slice stopped short of what was asked: "
                f"bytes [{off}, {end}) of {n} (the server's default cap). "
                "Name outputs[i].return.max_bytes, ask for the next slice "
                f"from {end}, or pass allow_prefix=True to take it")
    short = off <= 0 and (entry.get("truncated") is True or (
        isinstance(n, int) and got < n and "count" not in entry))
    if short and not allow_prefix:
        raise KboxMcpError(
            "mcp-tool", f"this output came back as a prefix: {got} of {n} "
            f"bytes. Set outputs[i].return.max_bytes = {n} (a volume blob "
            f"carries up to {RETURN_BLOB_CAP_BYTES} bytes), or pass "
            "allow_prefix=True to take the prefix")
    full = entry.get("full") if isinstance(entry.get("full"), dict) else None
    if enc == "volume" or full is not None:
        src = entry if full is None else full
        path, want_sha = src.get("file"), src.get("sha256")
        if not isinstance(path, str):
            raise KboxMcpError("mcp-tool", "a volume output entry without a "
                               "file")
        buf, off, echo = bytearray(), 0, None
        while True:
            r = call("fetch_blob", {"path": path, "offset": off,
                                    "max_bytes": _FETCH_OUTPUT_CHUNK,
                                    "delete_after": bool(delete_after)},
                     timeout_s=timeout_s, config=config)
            chunk = _decode_bytes(r.get("data_b64") or "", encoding=r.get("encoding"))
            buf += chunk
            off += len(chunk)
            if r.get("eof") or not chunk:
                echo = r.get("sha256")
                break
        raw = bytes(buf)
        if len(raw) != got:
            raise KboxMcpError("mcp-tool", f"{path}: paged {len(raw)} bytes, "
                               f"the entry says {got}")
        digest = hashlib.sha256(raw).hexdigest()
        for want in (want_sha, echo):
            if isinstance(want, str) and digest != want.lower():
                raise KboxMcpError(
                    "mcp-tool", f"{path}: paged bytes have sha256 "
                    f"{digest[:16]}..., expected {want[:16]}...")
        return raw
    data = entry.get("data")
    if not isinstance(data, str):
        raise KboxMcpError("mcp-tool", f"an inline output entry without "
                           f"data (encoding {enc!r})")
    raw = _decode_bytes(data, encoding=enc)
    if len(raw) != got:
        raise KboxMcpError("mcp-tool", f"inline output carries {len(raw)} "
                           f"bytes, the entry says {got}")
    # Inline sha256 names the whole buffer, so prefixes and count-trims cannot verify against it.
    want = entry.get("sha256")
    if isinstance(want, str) and len(raw) == n \
            and hashlib.sha256(raw).hexdigest() != want.lower():
        raise KboxMcpError("mcp-tool", "inline output bytes do not match "
                           "the entry's sha256")
    return raw
