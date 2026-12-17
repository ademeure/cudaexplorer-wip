"""The Python routing mirror of the Rust reference resolver (regen-rs core resolver.rs), the routing
`schema_decode.find_variant` serves.

It honors `opcode_parts`, `routing_disqualify` and `route_when` and ranks exactly as the resolver
(-reserved violations, specificity, then dict order); `gold_rows` takes no part. Parity fixture:
resolver_samples.txt, gate tests/test_variant_resolve_rules.py. It exists because find_variant
routes through a resident server that snapshots the schema, while learners mutate routing fields in
memory and must route against the live object:

  resolve = build_resolver(schema); v = resolve(ic)

A top-level `control_legality` table vetoes the routed winner as Resolver::find does (no sibling
catches it), using ctllaw.py's mirror of the engine; an unreadable table refuses every word.
`ranked_matches` and `candidate_rank` apply no veto (nor does resolver.rs `candidates`).
"""
from __future__ import annotations

import collections
import importlib.util
import os
from typing import Callable, Optional

from schema_decode import bit_field

_CTLLAW = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "migrate", "replay", "decoder", "ctllaw.py")
_ctllaw_mod = None


def _ctllaw():
    """ctllaw.py, loaded once by path (its directory is not on sys.path)."""
    global _ctllaw_mod
    if _ctllaw_mod is None:
        spec = importlib.util.spec_from_file_location("_variant_resolve_ctllaw", _CTLLAW)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ctllaw_mod = mod
    return _ctllaw_mod


def _decorated(o: dict, v: dict, ic: int) -> bool:
    """The engine's operand_decorated (the served `opdec` op)."""
    from schema_decode import operand_decorated
    return operand_decorated(o, v, ic)


def control_veto(schema: dict):
    """`veto(vk, v, ic) -> rule tag | None` for the control_legality table, or None without one
    (ControlLegality mirror)."""
    if "control_legality" not in schema:
        return None
    law = _ctllaw()
    table = schema["control_legality"]
    if law.malformed(table) is not None:
        return lambda vk, v, ic: "MALFORMED"

    def veto(vk: str, v: dict, ic: int):
        return law.check(
            table, vk, v, ic,
            lambda: law.printed_slots(v, ic, _decorated),
            renders=lambda ic_, o: law.operand_renders(v, ic_, o, _decorated))
    return veto


def routing_disqualified(v: dict, ic: int) -> bool:
    """True iff a `routing_disqualify` clause fires: `{"field": [s, l], "equals": V}` when equal, a
    legacy `[s, l]` when nonzero. Mirror of resolver.rs::routing_disqualified."""
    clauses = v.get("routing_disqualify")
    if not clauses:
        return False
    for c in clauses:
        if isinstance(c, dict):
            fld = c.get("field")
            if not fld:
                continue
            raw = bit_field(ic, fld[0], fld[1])
            if "equals" in c:
                if raw == c["equals"]:
                    return True
            elif "not_equals" in c:
                if raw != c["not_equals"]:
                    return True
            else:  # No comparator: nonzero.
                if raw != 0:
                    return True
        elif isinstance(c, (list, tuple)) and len(c) == 2:
            if bit_field(ic, c[0], c[1]) != 0:
                return True
    return False


def route_when_qualified(v: dict, ic: int) -> bool:
    """True iff every `route_when` clause holds: `{"field": windows, "value_in": [...]}`, windows
    composed LSB-first (a bare [s, l] is one window). No key always qualifies. Mirror of
    route_when_qualified."""
    clauses = v.get("route_when")
    if not clauses:
        return True
    for c in clauses:
        if not isinstance(c, dict):
            continue
        fld = c.get("field")
        if not fld:
            continue
        if isinstance(fld[0], (list, tuple)):
            val = 0
            shift = 0
            for w in fld:
                if len(w) == 2:
                    val |= bit_field(ic, w[0], w[1]) << shift
                    shift += w[1]
        elif len(fld) == 2:
            val = bit_field(ic, fld[0], fld[1])
        else:
            continue
        vset = c.get("value_in")
        if vset is None:
            continue
        if val not in vset:
            return False
    return True


def candidate_rank(v: dict, ic: int, file_index: int, *,
                    opcode_matched: bool = False) -> Optional[tuple[tuple, int]]:
    """(resolver_rank_key, specificity) when `v` accepts `ic`: the one definition of qualification
    and rank, shared by build_resolver (opcode_matched=True after its index lookup) and
    diagnostics."""
    if not opcode_matched:
        op = v.get("opcode") or {}
        if "value" not in op or bit_field(
                ic, op.get("start", 0), op.get("len", 0)) != op["value"]:
            return None

    specificity = 0
    for part in v.get("opcode_parts") or []:
        if "value" not in part:
            continue
        if bit_field(ic, part.get("start", 0), part.get("len", 0)) \
                != part["value"]:
            return None
        specificity += part.get("len", 0)
    if routing_disqualified(v, ic) or not route_when_qualified(v, ic):
        return None

    violations = sum(
        bit_field(ic, rb.get("start", 0), rb.get("len", 0))
        != rb.get("value", 0)
        for rb in v.get("reserved_bits") or []
    )
    # First in file wins a full tie (file_index is unique); the third component is pinned to 0 since
    # gold_rows left routing.
    key = (-violations, specificity, 0, -file_index)
    return key, specificity


def ranked_matches(schema: dict, ic: int) -> list[tuple[str, dict, int]]:
    """All qualified variants best-first: a full scan for explanation and audit surfaces."""
    out = []
    for idx, (vk, v) in enumerate((schema.get("variants") or {}).items()):
        match = candidate_rank(v, ic, idx)
        if match is not None:
            key, specificity = match
            out.append((key, vk, v, specificity))
    out.sort(key=lambda row: row[0], reverse=True)
    return [(vk, v, specificity) for _, vk, v, specificity in out]


def build_resolver(schema: dict) -> Callable[[int], Optional[dict]]:
    """`resolve(ic) -> variant | None`, indexed by opcode window and value (~1 lookup per ic)."""
    # window_index[(start, len)] -> {opcode_value: [(file_idx, key, variant)]}.
    window_index: dict[tuple[int, int], dict[int, list[tuple[int, str, dict]]]] = \
        collections.defaultdict(lambda: collections.defaultdict(list))
    for idx, (vk, v) in enumerate(schema.get("variants", {}).items()):
        op = v.get("opcode") or {}
        if "value" not in op:
            continue
        window_index[(op.get("start", 0), op.get("len", 0))][op["value"]].append(
            (idx, vk, v))
    veto = control_veto(schema)

    def resolve(ic: int) -> Optional[dict]:
        # None-init, as Rust: the least-dirty candidate wins even at >=2 reserved violations.
        best = best_vk = None
        best_key: Optional[tuple] = None
        for (st, ln), by_val in window_index.items():
            val = (ic >> st) & ((1 << ln) - 1)
            cands = by_val.get(val)
            if not cands:
                continue
            for idx, vk, v in cands:
                match = candidate_rank(
                    v, ic, idx, opcode_matched=True)
                if match is None:
                    continue
                key, _specificity = match
                if best_key is None or key > best_key:
                    best, best_vk = v, vk
                    best_key = key
        # control_legality vetoes the winner.
        if best is not None and veto is not None and veto(best_vk, best, ic) is not None:
            return None
        return best

    return resolve
