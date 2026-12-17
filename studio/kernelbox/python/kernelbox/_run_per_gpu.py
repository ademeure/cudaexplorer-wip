"""run_cubin@1 ``per_gpu_readback``: what every GPU of a multi-GPU item held.

A multi-GPU item replicates every output on each selected GPU, and only GPU zero's copy is
checked, timed and returned in ``outputs``. ``per_gpu_readback: {"returns": [...],
"before_launch": [...]}`` also returns ``per_gpu``, one block per GPU in device order, each with
an ``outputs`` list that mirrors the item's ``outputs`` entry for entry. ``returns`` names each
output's copy (``null`` or mode ``none`` for no copy, else ``inline`` or ``volume`` with
``max_bytes``), whatever GPU zero's own return is. An output with role ``input``, and any output
``before_launch`` names, is read from each GPU after the replication and before the first
launch, so it is what that GPU launched from. Every other output is read after the first
launch, before a repeat or a benchmark launches again. Each entry says which in ``captured``.
No digest is taken, because that would read every GPU's whole buffer home. The copies count
against the item's inline totals like any other return, so a request past those caps fails
with the cap's own words. The copies on GPUs 1 and up live only in the worker process, so they
come home through WORKER_REQ_READ_REPLICA (kbox_protocol.h).
"""
from __future__ import annotations

from typing import Any

from ._run_returns import _encode_return, _returned_short

KEY = "per_gpu_readback"

_COPY_RETURN_KEYS = frozenset({"mode", "max_bytes"})


def _is_count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _check_copy_return(r, label: str) -> None:
    if r is None:
        return
    if not isinstance(r, dict):
        raise ValueError(f"{label} must be null or a return dict, got {type(r).__name__}")
    unknown = sorted(str(k) for k in r if k not in _COPY_RETURN_KEYS)
    if unknown:
        raise ValueError(f"{label}: unknown keys {', '.join(map(repr, unknown))}; a copy's "
                         f"return reads {sorted(_COPY_RETURN_KEYS)}")
    mode = r.get("mode", "inline")
    if mode not in ("inline", "volume", "none"):
        raise ValueError(f"{label}.mode must be 'inline', 'volume' or 'none', got {mode!r}")
    if mode != "none" and not _is_count(r.get("max_bytes")):
        raise ValueError(f"{label}.max_bytes must be an int >= 0 (the copy's bytes)")


def wanted(payload: dict) -> "dict | None":
    """What the item asked: None, or ``{"returns": one return or None per output, "before": a
    set of output indices}``. Anything else refuses before any GPU work."""
    v = payload.get(KEY)
    if v is None or v is False:
        return None
    if not isinstance(v, dict):
        raise ValueError(f"{KEY} must be {{'returns': [a return or null per output], "
                         "'before_launch': [output indices]}} (every GPU's copy of each "
                         f"output beside GPU zero's), got {type(v).__name__}={v!r}")
    if payload.get("inputs"):
        raise ValueError(f"{KEY} reads the outputs[] buffers of each GPU, and this item also "
                         "has generated inputs[], which are not read back per GPU: declare "
                         "them as outputs with role 'input' and a seed")
    unknown = sorted(str(k) for k in v if k not in ("returns", "before_launch"))
    if unknown:
        raise ValueError(f"{KEY}: unknown keys {', '.join(map(repr, unknown))}; it reads "
                         "'returns' and 'before_launch'")
    n = len(payload.get("outputs") or [])
    rets = v.get("returns")
    if not isinstance(rets, list) or len(rets) != n:
        raise ValueError(f"{KEY}.returns must list one return (or null) per output: "
                         f"{n} outputs")
    for i, r in enumerate(rets):
        _check_copy_return(r, f"{KEY}.returns[{i}]")
    before = v.get("before_launch", [])
    if not isinstance(before, list) or not all(_is_count(b) and b < n for b in before):
        raise ValueError(f"{KEY}.before_launch must list output indices below {n}")
    return {"returns": rets, "before": set(before)}


def _policy(want: dict, i: int) -> dict:
    """Output ``i``'s copy return: mode none, or its mode and max_bytes with no digest."""
    r = want["returns"][i]
    if r is None or r.get("mode") == "none" or r.get("max_bytes") == 0:
        return {"mode": "none"}
    return {"mode": r.get("mode", "inline"), "max_bytes": int(r["max_bytes"]), "hash": False}


def _read_first(o: dict, i: int, want: dict) -> bool:
    return o.get("role") == "input" or i in want["before"]


def _nbytes(t) -> int:
    return t.numel() * t.element_size()


def _read(torch, session, i: int, gpu: int, t, length: int, replicate: bool) -> bytes:
    if length <= 0:
        return b""
    if gpu == 0 and not replicate:
        flat = t.detach().reshape(-1).contiguous().view(torch.uint8)
        return bytes(flat[:length].cpu().numpy().tobytes())
    return session._read_replica(i, gpu, 0, length, replicate=replicate)


def capture_inputs(torch, session, outputs_norm: list, views, want: dict) -> dict:
    """{(output index, gpu): bytes} of every output read before the launch (role input, or
    named in before_launch), read after the replication. The first read from a GPU above zero
    replicates, as the next RUN would have."""
    got: dict = {}
    count = int(getattr(session, "gpu_count", 1) or 1)
    first = count > 1 and bool(getattr(session, "_replicate_pending", False))
    for i, o in enumerate(outputs_norm):
        ret = _policy(want, i)
        if not _read_first(o, i, want) or ret["mode"] == "none":
            continue
        length = min(ret["max_bytes"], _nbytes(views[i]))
        for gpu in range(count):
            if length == 0:
                # nothing to read, so nothing replicated: a later read still must
                got[(i, gpu)] = b""
                continue
            # GPU zero's bytes are the session's own view, unless this read is the
            # one that replicates
            got[(i, gpu)] = _read(torch, session, i, gpu, views[i], length,
                                  replicate=first and gpu > 0)
            if gpu > 0:
                first = False
    return got


def capture_outputs(torch, session, outputs_norm: list, views, before: dict, want: dict, *,
                    total_returned: int, acct: dict) -> tuple[list, int]:
    """``result["per_gpu"]`` and the item's running inline total."""
    count = int(getattr(session, "gpu_count", 1) or 1)
    blocks = []
    for gpu in range(count):
        entries: list[Any] = []
        for i, o in enumerate(outputs_norm):
            t = views[i]
            ret = _policy(want, i)
            nbytes = _nbytes(t)
            entry: dict[str, Any] = {"nbytes": nbytes, "hash": False,
                                     "captured": ("before_launch" if _read_first(o, i, want)
                                                  else "after_launch")}
            if ret["mode"] == "none":
                entry.update(encoding="none", returned_bytes=0)
                entries.append(entry)
                continue
            raw = before.get((i, gpu))
            if raw is None:
                raw = _read(torch, session, i, gpu, t, min(ret["max_bytes"], nbytes),
                            replicate=False)
            fields, total_returned = _encode_return(
                memoryview(raw), ret, total_returned=total_returned,
                label=f"per_gpu[{gpu}].outputs[{i}]", acct=acct)
            entry.update(fields)
            if _returned_short(entry, ret, nbytes):
                entry["truncated"] = True
            entries.append(entry)
        blocks.append({"gpu": gpu, "outputs": entries})
    return blocks, total_returned
