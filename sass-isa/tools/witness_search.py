#!/usr/bin/env python3
"""Deterministic bounded search for a schema-owned instruction witness.

A miss is only ``budget_exhausted``: this heuristic search never proves that a
variant is unreachable.  Callers may prepend known corpus or assembler seeds;
all candidates share one budget and are resolved exactly once.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable, Iterable, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schema_decode as SD  # noqa: E402
import viewerstore as VS  # noqa: E402
import witness_contract as WC  # noqa: E402
import witness_shell as O  # noqa: E402

DEFAULT_BUDGET = 256
MAX_HEAD_BITS = 12
Resolve = Callable[[dict, list[int]], list[str | None]]


@dataclass(frozen=True)
class WitnessSearchResult:
    status: Literal["matched", "budget_exhausted"]
    witness: int | None
    probes: int
    budget: int

    @property
    def matched(self) -> bool:
        return self.status == "matched"

    @property
    def exhausted(self) -> bool:
        return not self.matched


@dataclass(frozen=True)
class WitnessCandidateSearchResult:
    """All exact-route candidates within one bounded search: a default publisher continues past the
    first hit, which may be CUDA-illegal or use a reserved value."""
    status: Literal["matched", "budget_exhausted"]
    witnesses: tuple[int, ...]
    probes: int
    budget: int

    @property
    def matched(self) -> bool:
        return bool(self.witnesses)


def head_domain_bits(variant: dict) -> list[int]:
    """Return encoded bits owned by the instruction-head render surface."""
    bits: set[int] = set()

    if isinstance(variant.get("reuse_gate_bit"), int):
        bits.add(variant["reuse_gate_bit"])

    def walk(node, parent=None):
        if isinstance(node, dict):
            bits.update(O.window_bits(node))
            if isinstance(node.get("bit"), int):
                bits.add(node["bit"])
            for key in ("when_bit_set", "when_bit_clear"):
                if isinstance(node.get(key), int):
                    bits.add(node[key])
            for key, value in node.items():
                walk(value, key)
        elif isinstance(node, list):
            for value in node:
                walk(value, parent)
        elif isinstance(node, int) and parent == "reuse_gate_bit":
            bits.add(node)

    for key in ("modifier_groups", "extra_modifier_groups", "flags",
                "conditional_modifiers"):
        walk(variant.get(key) or [])
    return sorted(bits)


def variant_windows(variant: dict) -> set[tuple[int, int]]:
    """Return route/render windows, including legacy single-part opcodes."""
    out: set[tuple[int, int]] = set()
    bit_keys = {
        "bit", "cnot_bit", "reuse_bit", "reuse_gate_bit",
        "emit_bit_set", "emit_bit_clear", "when_bit_set", "when_bit_clear",
    }

    def walk(node):
        if isinstance(node, dict):
            out.update(map(tuple, O.windows(node)))
            out.update((value, 1) for key, value in node.items()
                       if key in bit_keys and isinstance(value, int))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(variant)
    return {window for window in out if window[1] > 0}


def _seed_candidates(variant: dict, seeds: Iterable[int]):
    seeds = tuple(seeds)
    # Semantic projections (supplied operand contexts with reserved pins, learned overrides and
    # clean modeled-value axes) precede the broad search, so a small budget cannot be spent before
    # them.
    yield from seeds
    yield from WC.clean_candidate_expansion(variant, seeds)
    canonical = O.canonical_witness(variant, 0)
    yield canonical
    yield from (O.canonical_witness(variant, salt) for salt in range(1, 6))
    bits = head_domain_bits(variant)
    if 0 < len(bits) <= MAX_HEAD_BITS:
        yield from (O.set_bits(canonical, bits, raw)
                    for raw in range(1 << len(bits)))
    for group in variant.get("modifier_groups") or []:
        if not O.windows(group):
            continue
        values = (int(raw) for raw in (group.get("values") or {})
                  if str(raw).lstrip("-").isdigit())
        yield from (O.set_windows(canonical, O.windows(group), raw)
                    for raw in sorted(values))


def _sibling_probes(ic: int, windows: list[tuple[int, int]]):
    for start, length in windows:
        for raw in (1, (1 << length) - 1):
            yield O.set_windows(ic, [(start, length)], raw)
    for use_max in (False, True):
        combined = ic
        for start, length in windows:
            combined = O.set_windows(
                combined, [(start, length)], (1 << length) - 1 if use_max else 1)
        yield combined


# Scoreboard bits 110-115: where no variant of an opcode routes on them, probes differing only there
# ask one routing question (spending budget on both starved late head values). A reserved pin over
# them does rank candidates (sm_75 1309.BAR_R), so such an opcode keeps every probe distinct.
_SB_LO, _SB_HI = O.CTRL_SB_LO, O.CTRL_SB_LO + O.CTRL_SB_LEN
_SB_MASK = ((1 << O.CTRL_SB_LEN) - 1) << O.CTRL_SB_LO


def _routing_windows(variant: dict):
    """(start, len) of every field the router reads, or None for a routing-key shape this reader
    does not know."""
    out = []
    op = variant.get("opcode")
    for rec in [op] if isinstance(op, dict) else []:
        out.append(rec)
    for key in ("opcode_parts", "reserved_bits"):
        for rec in variant.get(key) or []:
            if not isinstance(rec, dict):
                return None
            out.append(rec)
    wins = []
    for rec in out:
        if not (isinstance(rec.get("start"), int) and isinstance(rec.get("len"), int)):
            return None
        wins.append((rec["start"], rec["len"]))
    for key in ("route_when", "routing_disqualify"):
        for clause in variant.get(key) or []:
            field = clause.get("field") if isinstance(clause, dict) else None
            if isinstance(field, list) and len(field) == 2 and all(isinstance(x, int) for x in field):
                field = [field]
            if not isinstance(field, list) or not field:
                return None
            for w in field:
                if not (isinstance(w, list) and len(w) == 2 and all(isinstance(x, int) for x in w)):
                    return None
                wins.append((w[0], w[1]))
    return wins


def _opcode_window(variant: dict):
    op = variant.get("opcode")
    if not isinstance(op, dict):
        op = next((p for p in variant.get("opcode_parts") or []
                   if isinstance(p, dict) and p.get("role") == "opcode"), None)
    if isinstance(op, dict) and all(isinstance(op.get(k), int) for k in ("start", "len", "value")):
        return op["start"], op["len"], op["value"]
    return None


_ROUTING = "scoreboard_routing"     # the table's name among a native schema's memos


def scoreboard_routing(schema: dict):
    """{(opcode start, len): {value: routes on 110-115?}}, or None when some routing is unreadable.
    Fresh per call (~5 ms) so schema edits are seen; once per native schema, which cannot change
    and whose variants are parsed as they are read. modcombo's index of a native schema reads
    every variant anyway and gives the table it built on the way (keep_scoreboard_routing)."""
    return VS.memo(schema, _ROUTING, lambda: _scoreboard_routing(schema))


def _scoreboard_routing(schema: dict):
    table: dict | None = {}
    for v in (schema.get("variants") or {}).values():
        table = routing_seen(table, v)
        if table is None:
            break
    return table


def routing_seen(table: dict, v: dict):
    """scoreboard_routing's `table` with variant `v` added, or None when v's routing is unreadable."""
    op, wins = _opcode_window(v), _routing_windows(v)
    if op is None or wins is None:
        return None
    sens = any(s < _SB_HI and s + n > _SB_LO for s, n in wins)
    vals = table.setdefault((op[0], op[1]), {})
    vals[op[2]] = vals.get(op[2], False) or sens
    return table


def keep_scoreboard_routing(schema: dict, table) -> None:
    """Give a native schema the table its caller built with routing_seen over every variant, in the
    schema's order, so that the first search does not parse them all for it."""
    VS.memo(schema, _ROUTING, lambda: table)


def probe_key(ic: int, table) -> int:
    """The routing question a probe asks: the word minus scoreboard bits when its opcode never
    routes on them, else the whole word."""
    if table is None:
        return ic
    for (start, length), vals in table.items():
        if vals.get((ic >> start) & ((1 << length) - 1)):
            return ic
    return ic & ~_SB_MASK


class _WitnessSearchState:
    """One search cursor, reusable by serial and cross-variant batching."""

    def __init__(self, schema: dict, variant_key: str, seeds: Iterable[int],
                 budget: int, windows: dict[str, set[tuple[int, int]]]):
        if budget <= 0:
            raise ValueError("witness search budget must be positive")
        variants = schema.get("variants")
        if not isinstance(variants, Mapping) or variant_key not in variants:
            raise KeyError(f"unknown variant {variant_key!r}")
        self.variants = variants
        self.variant_key = variant_key
        self.budget = budget
        self.windows = windows
        variant = variants[variant_key]
        # A witness routes to the requested node, not the template it was cloned from: accepting
        # a synthesized variant's donor as an alias would certify the wrong opcode.
        self.accepted = {variant_key}
        self.own = self._windows(variant_key)
        self.seed_iter = iter(_seed_candidates(variant, seeds))
        self.sb_table = scoreboard_routing(schema)
        self.pending: deque[int] = deque()
        self.seen: set[int] = set()
        self.prefer_probe = False

    def _windows(self, variant_key):
        cached = self.windows.get(variant_key)
        if cached is None:
            cached = variant_windows(self.variants[variant_key])
            self.windows[variant_key] = cached
        return cached

    def key(self, ic):
        return probe_key(ic, self.sb_table)

    def next_batch(self):
        batch, keys = [], set()
        while len(batch) < min(16, self.budget - len(self.seen)):
            candidate = None
            for _choice in range(2):
                if self.prefer_probe and self.pending:
                    candidate = self.pending.popleft()
                else:
                    candidate = next(self.seed_iter, None)
                self.prefer_probe = not self.prefer_probe
                if candidate is not None:
                    break
            if candidate is None:
                if self.pending:
                    candidate = self.pending.popleft()
                else:
                    break
            key = self.key(candidate)
            if key not in self.seen and key not in keys:
                keys.add(key)
                batch.append(candidate)
        return batch

    def consume(self, batch, hits):
        self.seen.update(map(self.key, batch))
        for ic, hit in zip(batch, hits):
            if hit in self.accepted:
                return WitnessSearchResult(
                    "matched", ic, len(self.seen), self.budget)
            landed = self.variants.get(hit) if hit else None
            if landed:
                extra = sorted(self._windows(hit) - self.own)
                if extra:
                    self.pending.extend(_sibling_probes(ic, extra))
        return None

    def exhausted(self):
        return WitnessSearchResult(
            "budget_exhausted", None, len(self.seen), self.budget)


def search_witness(schema: dict, variant_key: str, *, seeds: Iterable[int] = (),
                   budget: int = DEFAULT_BUDGET,
                   resolve: Resolve | None = None) -> WitnessSearchResult:
    """Find a self/alias-routing witness; a miss means nothing. Seeds alternate with probes of
    windows owned only by siblings they land on."""
    resolver = resolve or SD.find_variant_keys
    state = _WitnessSearchState(schema, variant_key, seeds, budget, {})
    while len(state.seen) < budget:
        batch = state.next_batch()
        if not batch:
            break
        hits = resolver(schema, batch)
        if len(hits) != len(batch):
            raise ValueError("witness resolver returned the wrong number of rows")
        result = state.consume(batch, hits)
        if result is not None:
            return result
    return state.exhausted()


def search_witness_candidates(
        schema: dict, variant_key: str, *, seeds: Iterable[int] = (),
        budget: int = DEFAULT_BUDGET,
        resolve: Resolve | None = None) -> WitnessCandidateSearchResult:
    """Every exact self-route of the bounded search (same state machine and budget); oracle gates
    and ranking are the caller's."""
    resolver = resolve or SD.find_variant_keys
    state = _WitnessSearchState(schema, variant_key, seeds, budget, {})
    matched: list[int] = []
    matched_set: set[int] = set()
    while len(state.seen) < budget:
        batch = state.next_batch()
        if not batch:
            break
        hits = resolver(schema, batch)
        if len(hits) != len(batch):
            raise ValueError("witness resolver returned the wrong number of rows")
        state.seen.update(map(state.key, batch))
        for ic, hit in zip(batch, hits):
            if hit in state.accepted:
                if ic not in matched_set:
                    matched.append(ic)
                    matched_set.add(ic)
                continue
            landed = state.variants.get(hit) if hit else None
            if landed:
                extra = sorted(state._windows(hit) - state.own)
                if extra:
                    state.pending.extend(_sibling_probes(ic, extra))
    return WitnessCandidateSearchResult(
        "matched" if matched else "budget_exhausted",
        tuple(matched), len(state.seen), budget,
    )


def search_witnesses(schema: dict, variant_keys: Iterable[str], *,
                     budget: int = DEFAULT_BUDGET,
                     resolve: Resolve | None = None
                     ) -> dict[str, WitnessSearchResult]:
    """Many variants, round-batched: routing is row-wise, so each cursor's order, budget and result
    are unchanged with one engine round trip per round."""
    resolver = resolve or SD.find_variant_keys
    ordered_keys = list(variant_keys)
    windows: dict[str, set[tuple[int, int]]] = {}
    active = [
        _WitnessSearchState(schema, key, (), budget, windows)
        for key in ordered_keys
    ]
    results = {}
    while active:
        work = []
        flat = []
        for state in active:
            batch = state.next_batch()
            if not batch:
                results[state.variant_key] = state.exhausted()
                continue
            work.append((state, batch, len(flat)))
            flat.extend(batch)
        if not flat:
            break
        hits = resolver(schema, flat)
        if len(hits) != len(flat):
            raise ValueError("witness resolver returned the wrong number of rows")
        next_active = []
        for state, batch, start in work:
            result = state.consume(batch, hits[start:start + len(batch)])
            if result is None:
                next_active.append(state)
            else:
                results[state.variant_key] = result
        active = next_active
    return {key: results[key] for key in ordered_keys}
