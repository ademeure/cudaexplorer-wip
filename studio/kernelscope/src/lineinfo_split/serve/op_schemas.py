"""The request schema of every op, read by ``GET /api/ops``, the MCP binding's
``tools/list``, the dispatcher's unknown-key refusal and the unknown-endpoint
close matches.

Which keys an op accepts is its own frozenset, named in ``_OPERATIONS`` and
exposed through ``ACCEPTED_KEYS_AT``; the dispatcher refuses any other key
(``unknown_key``) for both bindings. ``OP_SCHEMAS`` (entries in
op_schemas_measure.py and op_schemas_manage.py) only documents them: type,
``required``, ``default``, ``enum`` and one short ``doc`` clause. Keys meaning
the same in every op are documented once in ``SHARED_KEY_DOCS`` and listed with
their type only, since tools/list is a per-session token cost (tests pin a
ceiling). A test pins schema and frozenset to each other for every op.
"""
from __future__ import annotations

import difflib
import importlib

from . import _OPERATIONS
from typing import Dict, List, Optional

from .op_schema_keys import (LAUNCH_KEYS, SHARED_KEY_DOCS, TRANSPORT_KEY_TYPES,
                             _k, with_shared_docs)
from .op_schemas_manage import MANAGE_SCHEMAS
from .op_schemas_measure import MEASURE_SCHEMAS
from .climb_ops import CLIMB_SCHEMAS

__all__ = ["OP_SCHEMAS", "LAUNCH_KEYS", "SHARED_KEY_DOCS", "with_shared_docs",
           "ACCEPTED_KEYS_AT",
           "accepted_keys", "schema_for", "summary", "catalog", "close_matches"]


OP_SCHEMAS: Dict[str, dict] = {**MEASURE_SCHEMAS, **MANAGE_SCHEMAS, **CLIMB_SCHEMAS}

# where each op's accepted keys live (``"module:ATTR"``), read at call time so
# the op's own constant is the one source
ACCEPTED_KEYS_AT: Dict[str, str] = {
    name: op.keys for name, op in _OPERATIONS.items()
}


# the documented keys of nested closed vocabularies (``_k(keys=...)``)
NESTED_DOCS: Dict[str, Dict[str, dict]] = {
    # a run's bench object (plan_eval.bench_wire judges the values and quotes their bounds)
    "..plan_eval:BENCH_KEYS": {
        "benchtime": _k("number", "seconds of timed samples (not with phased)"),
        "warmup": _k("integer", "untimed launches before timing"),
        "wall_time": _k("boolean", "add wall-clock stats beside the GPU-event stats"),
        "launches": _k("integer|string", "launches per timed sample, or \"auto\""),
        "launch_window_us": _k("number", "with launches \"auto\": a sample's length in us"),
        "l2_start": _k("string", "the L2 state each timed launch starts from"),
        "l2_mode": _k("string", "the L2 preparation (older spelling of l2_start)"),
        "l2_flush": _k("boolean", "legacy L2 switch"),
        "l2_dirty": _k("boolean", "legacy L2 switch"),
        "l2_read_only": _k("boolean", "legacy L2 switch"),
        "phased": _k("boolean|object", "phased timing: true (the server's defaults) or its "
                                       "settings"),
        "power": _k("boolean|string", "board power while timing: true, false or \"raw\""),
        "launch_times": _k("boolean", "record every launch's time, warm-ups too"),
        "verify_last_launch": _k("boolean", "also check the outputs the last timed launch "
                                            "left (probes skipped): a difference withholds "
                                            "the time"),
        "readback_last_launch": _k("boolean", "the .h5 and outputs hold the last timed "
                                              "launch's, not the first launch's"),
        "span": _k("string", "the buffer parameter each CTA writes its %globaltimer stamps "
                             "into: bench.span is then the kernel's own time"),
        "pre": _k("string|object", "a function of the same build run before every timed launch, "
                                   "outside the timing, on the kernel's parameters: its name, or "
                                   "{function, grid?, block?, smem?}"),
    },
    "textedit:_RUN_VOCAB": {
        # wait_s is the dispatcher's (run_pending.py): an edit's run waits
        **{k: v for k, v in OP_SCHEMAS["sassrun"]["request"].items()
           if k not in ("wait_s", "placement_wait_s")},
        "ref": _k("string", "refused: the run carries the just-applied bytes"),
        "remember": _k("boolean", "always false: an edit's run is never remembered"),
    },
}


def _resolve(ref: str) -> frozenset:
    """``"module:ATTR"`` in this package, or ``"..module:ATTR"`` in lineinfo_split -> the key
    set it names."""
    mod, _, attr = ref.partition(":")
    name = mod if mod.startswith(".") else "." + mod
    return frozenset(getattr(importlib.import_module(name, __package__), attr))


def accepted_keys(op: str, fn=None) -> Optional[frozenset]:
    """The keys ``op`` accepts, without the ``_`` seams of dispatch and tests.
    None for an op without a declared set, or, given ``fn``, for a handler that
    is not the op's own (a test stand-in): the dispatcher leaves both open."""
    ref = ACCEPTED_KEYS_AT.get(op)
    if ref is None:
        return None
    if fn is not None and getattr(fn, "__module__", None) != \
            f"{__package__}.{ref.partition(':')[0]}":
        return None
    # transport keys are every op's, even where an op's set names one
    return frozenset(k for k in _resolve(ref)
                     if not str(k).startswith("_") and k not in TRANSPORT_KEY_TYPES)


def _keys_in_order(name: str) -> List[str]:
    """Accepted keys in the table's order, then undocumented accepted keys, then
    the transport keys: the schema never hides a key the op takes."""
    doc = (OP_SCHEMAS.get(name) or {}).get("request", {})
    keys = accepted_keys(name)
    if keys is None:
        return list(doc)
    own = [k for k in doc if k in keys] + sorted(k for k in keys if k not in doc)
    return own + [k for k in TRANSPORT_KEY_TYPES if k not in keys]


def _doc_of(name: str, key: str) -> Optional[dict]:
    """A key's own doc, else (a transport key) its TRANSPORT_KEY_TYPES entry."""
    own = (OP_SCHEMAS.get(name) or {}).get("request", {}).get(key)
    return own if own is not None else TRANSPORT_KEY_TYPES.get(key)


def _types(spelling: str):
    t = spelling.split("|")
    return t[0] if len(t) == 1 else t


def _prop(k: Optional[dict]) -> dict:
    """A documented key as a JSON-schema property; a shared key carries its
    type only, so tools/list does not repeat its explanation per tool."""
    if not k:
        return {}
    p = {"description": k["doc"]} if k.get("doc") else {}
    p["type"] = _types(k["type"])
    if k.get("enum") is not None:
        p["enum"] = k["enum"]
    # absent means false: GET /api/ops shows it, the per-session tools/list does not pay for it
    if k.get("default") is not None and k["default"] is not False:
        p["default"] = k["default"]
    if k.get("items"):
        p["items"] = {"type": _types(k["items"])}
    if k.get("keys"):
        # names and types only: repeating every description would double tools/list
        docs = NESTED_DOCS.get(k["keys"], {})
        p["properties"] = {n: ({"type": _types(docs[n]["type"])} if n in docs else {})
                           for n in sorted(_resolve(k["keys"]))}
        p["additionalProperties"] = False
    return p


def schema_for(name: str) -> dict:
    """The MCP ``inputSchema`` of ``name``: EXACTLY the keys the op accepts
    (``accepted_keys``, then the dispatcher's transport keys), each
    documented from ``OP_SCHEMAS``.  No ``additionalProperties: false``: the
    dispatcher refuses any other key itself (``code: unknown_key``), and the
    flag would cost bytes in every tool of tools/list."""
    props: Dict[str, dict] = {}
    required: List[str] = []
    for key in _keys_in_order(name):
        k = _doc_of(name, key)
        props[key] = _prop(k)
        if (k or {}).get("required"):
            required.append(key)
    out = {"type": "object", "properties": props}
    if required:
        out["required"] = required
    return out


def summary(name: str, fn=None) -> str:
    """ONE summary per op, for the catalog and the MCP tool description: the
    schema's, else the handler docstring's first paragraph on one line."""
    spec = OP_SCHEMAS.get(name) or {}
    if spec.get("summary"):
        return spec["summary"]
    doc = (getattr(fn, "__doc__", None) or "").strip()
    return " ".join(doc.split("\n\n")[0].split()) or f"the /api/{name} operation"


def catalog(ops: dict) -> List[dict]:
    """``GET /api/ops``: every op of the table with its request schema: the
    keys it accepts, documented (a shared key with its SHARED_KEY_DOCS
    text; a nested object's ``keys`` lists the keys that object accepts)."""
    out = []
    for name in sorted(ops):
        fn, herm = ops[name]
        spec = OP_SCHEMAS.get(name, {})
        request = {}
        for key in _keys_in_order(name):
            k = dict(_doc_of(name, key) or {})
            if k.get("keys"):
                k["keys"] = sorted(_resolve(k["keys"]))
            if not k.get("doc") and key in SHARED_KEY_DOCS:
                k["doc"] = SHARED_KEY_DOCS[key]
            request[key] = k
        entry = {"name": name, "method": f"POST /api/{name}",
                 "hermetic": herm if isinstance(herm, bool) else "depends on the request",
                 "summary": summary(name, fn),
                 "request": request}
        for key in ("reply", "next"):
            if spec.get(key):
                entry[key] = spec[key]
        out.append(entry)
    return out


def close_matches(name: str, ops, n: int = 3) -> List[str]:
    return difflib.get_close_matches(name, sorted(ops), n=n, cutoff=0.5)
