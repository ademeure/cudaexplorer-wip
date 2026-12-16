"""Shared correctness contract for a published/default instruction witness.

A word is certified only when the live resolver routes it to the exact requested key, nvdisasm
accepts it for the owning arch, and the schema's normalized text equals nvdisasm's. Among certified
candidates a word without reserved or placeholder values wins, then provenance. No mnemonic, opcode,
arch or bit vocabulary here: the caller injects routing, rendering and oracle results.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import itertools
import json
import re
from typing import Iterable, Mapping
import weakref

from rsi_core.sass_text import squash_ws


FORMAT = "sass-isa-certified-default-witness-v1"
_PLACEHOLDER_PART = re.compile(
    r"^(?:INVALID\d*|UNKNOWN\d*|\?+.*)$", re.IGNORECASE)
_HEAD_PART = re.compile(r"[.:]")


# Comparison spelling of a disassembled row: rsi_core.sass_text.squash_ws, not the audit
# `norm_sass`; the witness data was written in this form (rulings.json).
norm_sass = squash_ws


def sample_digest(samples: Mapping) -> str:
    """Hash every displayed example, excluding its separately checked file metadata."""
    data = {name: rows for name, rows in samples.items() if name != "_meta"}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def index_digest(meta: Mapping, other_sha256: str, rows: Mapping) -> str:
    """Bind both disassemblers to the schema and the complete generated witness index."""
    payload = json.dumps([FORMAT, meta["arch"], meta["schema_sha256"], meta["nvdisasm_sha256"],
                          other_sha256, meta["samples_sha256"], rows], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def generated_oracle(meta, rows):
    """The second disassembler is valid only for this exact schema and entire index."""
    cert = meta.get("witness_certification")
    if (meta.get("generator") != "schema-examples@1" or not isinstance(cert, dict)
            or cert.get("contract") != FORMAT or not isinstance(meta.get("samples_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", meta["samples_sha256"])):
        return None
    other = cert.get("additional_oracle")
    if not isinstance(other, dict):
        return None
    primary = meta.get("nvdisasm_sha256")
    secondary = other.get("nvdisasm_sha256")
    if (not all(isinstance(key, str) and re.fullmatch(r"[0-9a-f]{64}", key) for key in (primary, secondary))
            or primary == secondary or cert.get("defaults") != len(rows)
            or other.get("index_sha256") != index_digest(meta, secondary, rows)):
        return None
    return secondary


def placeholder_text(text: object) -> bool:
    """Whether a modifier spelling contains a reserved/pseudo token."""
    return any(
        _PLACEHOLDER_PART.fullmatch(part) is not None
        for part in _HEAD_PART.split(str(text or ""))
        if part
    )


def windows(node: Mapping) -> list[tuple[int, int]]:
    bits = node.get("bits")
    if isinstance(bits, list):
        return [
            (int(window[0]), int(window[1]))
            for window in bits
            if (isinstance(window, (list, tuple)) and len(window) == 2
                and isinstance(window[0], int)
                and isinstance(window[1], int) and window[1] > 0)
        ]
    start, length = node.get("start"), node.get("len")
    if isinstance(start, int) and isinstance(length, int) and length > 0:
        return [(start, length)]
    return []


def read_windows(ic: int, wins: Iterable[tuple[int, int]]) -> int:
    value = 0
    shift = 0
    for start, length in wins:
        value |= ((ic >> start) & ((1 << length) - 1)) << shift
        shift += length
    return value


def write_windows(ic: int, wins: Iterable[tuple[int, int]], raw: int) -> int:
    """Scatter one logical value through possibly non-contiguous windows."""
    shift = 0
    for start, length in wins:
        mask = ((1 << length) - 1) << start
        ic = (ic & ~mask) | (((int(raw) >> shift) << start) & mask)
        shift += length
    return ic & ((1 << 128) - 1)


def value_is_clean(group: Mapping, raw: int) -> bool:
    """True only for a declared, non-illegal, non-placeholder group value."""
    values = group.get("values")
    if not isinstance(values, Mapping):
        return True
    key = str(raw)
    if key not in values and raw not in values:
        return False
    spelling = values.get(key, values.get(raw))
    status = group.get("value_status") or group.get("valueStatus") or {}
    if isinstance(status, Mapping) and status.get(key) == "illegal":
        return False
    return spelling is not None and not placeholder_text(spelling)


# clean_values costs a regex per entry, and rescanning multi-million-entry tables cost one evidence
# claim ~6 hours. Keyed on the mappings' identities; producers must replace, never mutate, those
# mappings, and callers treat the list as immutable. A plain dict is pinned by its entry. A mapping
# that can be referenced weakly is not, and its entry goes when it does: the viewer's schema store
# (viewerstore) parses a variant again after it drops one, and a pin on each copy kept them all.
_CLEAN_CACHE: dict[tuple[int, int], tuple] = {}


def _cache_ref(obj, key: tuple):
    """How a _CLEAN_CACHE entry holds one of its mappings: a call that gives the mapping back,
    weak when the mapping allows it."""
    def forget(ref):
        hit = _CLEAN_CACHE.get(key)
        if hit is not None and (hit[0] is ref or hit[1] is ref):   # not an id used again since
            _CLEAN_CACHE.pop(key, None)
    try:
        return weakref.ref(obj, forget)
    except TypeError:
        return lambda: obj


@functools.lru_cache(maxsize=4096)
def _placeholder_part(part: str) -> bool:
    return _PLACEHOLDER_PART.fullmatch(part) is not None


def clean_values(group: Mapping) -> list[int]:
    values = group.get("values")
    if not isinstance(values, Mapping):
        return []
    status = group.get("value_status") or group.get("valueStatus") or None
    key = (id(values), 0 if status is None else id(status))
    hit = _CLEAN_CACHE.get(key)
    if hit is not None and hit[0]() is values \
            and (status is None or hit[1]() is status):
        return hit[2]
    illegal = status if isinstance(status, Mapping) else {}
    out = []
    for k, spelling in values.items():
        try:
            raw = int(k)
        except (TypeError, ValueError):
            continue
        text = str(raw)
        if k != text:
            # a key that is not the value's own decimal text: value_is_clean looks it up
            if value_is_clean(group, raw):
                out.append(raw)
        # value_is_clean(group, raw) for the entry in hand, with each dotted part's regex kept
        elif spelling is not None and illegal.get(text) != "illegal" and not any(
                _placeholder_part(part) for part in _HEAD_PART.split(str(spelling or "")) if part):
            out.append(raw)
    result = sorted(set(out))
    _CLEAN_CACHE[key] = (_cache_ref(values, key),
                         None if status is None else _cache_ref(status, key), result)
    return result


def best_modeled_value(group: Mapping) -> int | None:
    """The deterministic clean default, preserving a clean learned witness."""
    learned = group.get("witness_value")
    learned = (learned if isinstance(learned, int)
               and not isinstance(learned, bool) else None)
    clean = clean_values(group)
    if learned in clean:
        return learned
    if clean:
        seen = {str(value) for value in
                (group.get("value_seen") or group.get("valueSeen") or [])}
        return next((value for value in clean if str(value) in seen), clean[0])
    return learned


def value_groups(node) -> Iterable[Mapping]:
    """Walk every modeled value table, including operand-nested groups."""
    if isinstance(node, Mapping):
        if isinstance(node.get("values"), Mapping) and windows(node):
            yield node
        for value in node.values():
            yield from value_groups(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from value_groups(value)


def _route_parts(variant: Mapping) -> list[Mapping]:
    parts = list(variant.get("opcode_parts") or [])
    if not parts and isinstance(variant.get("opcode"), Mapping):
        parts = [variant["opcode"]]
    return parts


def _write_records(ic: int, records: Iterable[Mapping]) -> int:
    for record in records:
        wins = windows(record)
        if wins:
            try:
                ic = write_windows(ic, wins, int(record.get("value", 0)))
            except (TypeError, ValueError):
                continue
    return ic


def build_witness_ic(variant: Mapping) -> int:
    """THE synthesized default witness for one variant: reserved values, clean group defaults,
    witness overrides, guard 0, sentinel fill for `emit:"nonsentinel"` predicates, then routing
    parts last so route ownership wins. The caller certifies (certify_candidate)."""
    ic = _write_records(0, variant.get("reserved_bits") or [])
    for group in variant.get("modifier_groups") or []:
        raw = best_modeled_value(group)
        wins = windows(group)
        if wins and isinstance(raw, int) and not isinstance(raw, bool):
            ic = write_windows(ic, wins, raw)
    for override in variant.get("witness_overrides") or []:
        raw = override.get("value")
        wins = windows(override)
        if wins and isinstance(raw, int) and not isinstance(raw, bool):
            ic = write_windows(ic, wins, raw)
    predicate = variant.get("predicate")
    if predicate:
        ic = write_windows(ic, windows(predicate), 0)
    for operand in variant.get("operands") or []:
        if operand.get("kind") == "P" and operand.get("emit") == "nonsentinel":
            for start, length in windows(operand):
                ic = write_windows(ic, [(start, length)], (1 << length) - 1)
            cnot = operand.get("cnot_bit")
            if isinstance(cnot, int) and not isinstance(cnot, bool):
                ic = write_windows(ic, [(cnot, 1)], 1)
    # A value-less routing part is descriptive, not a pin (the resolver skips it). An explicit bits
    # list is authoritative even when empty; malformed records are skipped.
    return _write_records(
        ic, [p for p in _route_parts(variant) if "value" in p])


def project_clean_candidate(variant: Mapping, ic: int = 0, *,
                            honor_witness_overrides: bool = False) -> int:
    """Project bits into a deterministic clean shell: clean values, reserved pins, routing (zero
    violations on a consistent schema). `honor_witness_overrides` mirrors producer defaults;
    trying both exposes a contradictory reserved pin."""
    groups = list(value_groups(variant))
    if honor_witness_overrides:
        ic = _write_records(ic, variant.get("reserved_bits") or [])
    for group in groups:
        raw = best_modeled_value(group)
        if raw is not None:
            ic = write_windows(ic, windows(group), raw)
    if not honor_witness_overrides:
        ic = _write_records(ic, variant.get("reserved_bits") or [])
    else:
        ic = _write_records(ic, variant.get("witness_overrides") or [])
    # Exact route ownership wins.
    return _write_records(ic, _route_parts(variant))


def clean_candidate_expansion(variant: Mapping, seeds: Iterable[int] = (),
                              limit: int = 128) -> tuple[int, ...]:
    """Bounded deterministic clean/reserved projections, before any route probe: every operand
    context under both projections, then each clean value; small joint domains exhaustively. A
    miss proves nothing."""
    if limit <= 0:
        return ()
    bases = []
    for value in [*seeds, 0]:
        try:
            value = int(value) & ((1 << 128) - 1)
        except (TypeError, ValueError):
            continue
        if value not in bases:
            bases.append(value)
    groups = [(group, clean_values(group))
              for group in value_groups(variant)]
    groups = [(group, values) for group, values in groups if values]
    out: list[int] = []
    seen: set[int] = set()

    def add(value):
        value &= (1 << 128) - 1
        if value not in seen and len(out) < limit:
            seen.add(value)
            out.append(value)

    # Both interpretations per context before value expansion can use the cap.
    for base in bases:
        add(project_clean_candidate(
            variant, base, honor_witness_overrides=False))
    for base in bases:
        add(project_clean_candidate(
            variant, base, honor_witness_overrides=True))

    # One-axis coverage finds a legal non-default value without a Cartesian blowup.
    for base in bases:
        reserved = project_clean_candidate(
            variant, base, honor_witness_overrides=False)
        witnessed = project_clean_candidate(
            variant, base, honor_witness_overrides=True)
        for group, values in groups:
            wins = windows(group)
            for raw in values:
                if len(out) >= limit:
                    # `add` takes nothing more and nothing below does anything else, so the rest
                    # of a joint table (196,662 clean values in sm_120a's F2FP) is not walked
                    return tuple(out)
                candidate = write_windows(reserved, wins, raw)
                candidate = _write_records(
                    candidate, variant.get("reserved_bits") or [])
                add(_write_records(candidate, _route_parts(variant)))
                candidate = write_windows(witnessed, wins, raw)
                candidate = _write_records(
                    candidate, variant.get("witness_overrides") or [])
                add(_write_records(candidate, _route_parts(variant)))

    # Exhaustive while the joint clean domain is small, so two-field interactions are seen.
    products = 1
    for _group, values in groups:
        products *= len(values)
        if products > limit:
            break
    if groups and products <= limit:
        for values in itertools.product(*(values for _group, values in groups)):
            for honor in (False, True):
                candidate = project_clean_candidate(
                    variant, bases[0], honor_witness_overrides=honor)
                for (group, _choices), raw in zip(groups, values):
                    candidate = write_windows(candidate, windows(group), raw)
                records = (variant.get("witness_overrides") or []) if honor \
                    else (variant.get("reserved_bits") or [])
                candidate = _write_records(candidate, records)
                add(_write_records(candidate, _route_parts(variant)))
    return tuple(out)


def reserved_constraint_violations(variant: Mapping, ic: int) -> list[dict]:
    """Detailed reserved-pin mismatches for one concrete instruction."""
    out = []
    for index, reserved in enumerate(variant.get("reserved_bits") or []):
        wins = windows(reserved)
        if not wins:
            continue
        try:
            expected = int(reserved.get("value", 0))
        except (TypeError, ValueError):
            continue
        actual = read_windows(ic, wins)
        if actual != expected:
            differing = []
            logical = 0
            for start, length in wins:
                for offset in range(length):
                    if ((actual >> logical) & 1) != ((expected >> logical) & 1):
                        differing.append(start + offset)
                    logical += 1
            out.append({
                "kind": "reserved-value",
                "reserved_index": index,
                "windows": [[start, length] for start, length in wins],
                "expected": expected,
                "actual": actual,
                "conflicting_bits": differing,
            })
    return out


def default_constraint_conflicts(variant: Mapping) -> list[dict]:
    """Reserved pins vs later default writers: a different value in a reserved bit means two
    exclusive defaults; the caller's oracle check decides."""
    projected = project_clean_candidate(
        variant, 0, honor_witness_overrides=True)
    return reserved_constraint_violations(variant, projected)


def reserved_repair_plan(variant: Mapping, certified_ic: int) -> list[dict]:
    """Minimal reserved edits implied by a certified default, only on spans already in conflict. The
    caller certifies."""
    conflicts = {row["reserved_index"]: row
                 for row in default_constraint_conflicts(variant)}
    plan = []
    reserved = variant.get("reserved_bits") or []
    for index, conflict in conflicts.items():
        record = reserved[index]
        wins = windows(record)
        old = int(record.get("value", 0))
        candidate = read_windows(certified_ic, wins)
        new = old
        logical = 0
        conflict_bits = set(conflict["conflicting_bits"])
        exercises_conflict = True
        for start, length in wins:
            for offset in range(length):
                absolute = start + offset
                if absolute in conflict_bits:
                    # The candidate must exercise the conflicting side; operand salt never reaches
                    # the pin.
                    wanted = (conflict["actual"] >> logical) & 1
                    if ((candidate >> logical) & 1) != wanted:
                        exercises_conflict = False
                        break
                    if wanted:
                        new |= 1 << logical
                    else:
                        new &= ~(1 << logical)
                logical += 1
            if not exercises_conflict:
                break
        if exercises_conflict and new != old:
            plan.append({
                "reserved_index": index,
                "old": old,
                "new": new,
                "windows": [[start, length] for start, length in wins],
                "conflicting_bits": sorted(conflict_bits),
            })
    return plan


def apply_reserved_repair(variant: dict, plan: Iterable[Mapping]) -> None:
    """Apply a certified reserved_repair_plan in place."""
    reserved = variant.get("reserved_bits") or []
    for row in plan:
        index = int(row["reserved_index"])
        if index < 0 or index >= len(reserved):
            raise IndexError(f"reserved repair index {index} out of range")
        current = int(reserved[index].get("value", 0))
        if current != int(row["old"]):
            raise ValueError(
                f"reserved repair stale at index {index}: "
                f"expected {row['old']}, found {current}")
        reserved[index]["value"] = int(row["new"])


@dataclass(frozen=True)
class WitnessQuality:
    placeholder_groups: int
    illegal_or_unknown_groups: int
    reserved_bit_violations: int
    rendered_placeholder: bool

    @property
    def clean(self) -> bool:
        return not (
            self.placeholder_groups
            or self.illegal_or_unknown_groups
            or self.reserved_bit_violations
            or self.rendered_placeholder
        )

    @property
    def rank(self) -> tuple[int, int, int, int, int]:
        # `clean` first; select_best() appends provenance.
        return (
            0 if self.clean else 1,
            # Do not prefer a printed reserved token over an ordinary oracle-accepted instruction.
            int(self.rendered_placeholder),
            self.illegal_or_unknown_groups,
            self.placeholder_groups,
            self.reserved_bit_violations,
        )

    def as_dict(self) -> dict:
        return {
            "clean": self.clean,
            "placeholder_groups": self.placeholder_groups,
            "illegal_or_unknown_groups": self.illegal_or_unknown_groups,
            "reserved_bit_violations": self.reserved_bit_violations,
            "rendered_placeholder": self.rendered_placeholder,
        }


def witness_quality(variant: Mapping, ic: int,
                    oracle_sass: str | None = None) -> WitnessQuality:
    placeholders = unknown = 0
    for group in value_groups(variant):
        raw = read_windows(ic, windows(group))
        values = group.get("values") or {}
        key = str(raw)
        spelling = values.get(key, values.get(raw))
        status = group.get("value_status") or group.get("valueStatus") or {}
        if key not in values and raw not in values:
            unknown += 1
        elif isinstance(status, Mapping) and status.get(key) == "illegal":
            unknown += 1
        elif spelling is None:
            unknown += 1
        elif placeholder_text(spelling):
            placeholders += 1
    violations = len(reserved_constraint_violations(variant, ic))
    rendered_placeholder = any(
        placeholder_text(token.rstrip(",;|)]"))
        for token in norm_sass(oracle_sass).split())
    return WitnessQuality(
        placeholder_groups=placeholders,
        illegal_or_unknown_groups=unknown,
        reserved_bit_violations=violations,
        rendered_placeholder=rendered_placeholder,
    )


def certify_candidate(*, variant_key: str, variant: Mapping, ic: int,
                      routed_key: str | None, schema_sass: str | None,
                      oracle_sass: str | None, source: str,
                      source_priority: int = 100,
                      source_order: int = 0) -> dict:
    """Return a stable accepted/rejected receipt for one candidate word."""
    base = {
        "ic": int(ic),
        "ic_hex": f"{int(ic):032x}",
        "vk": variant_key,
        "source": source,
        "source_priority": int(source_priority),
        "source_order": int(source_order),
        "landed_vk": routed_key,
    }
    if routed_key != variant_key:
        return {**base, "certified": False, "reason": "wrong-route"}
    if not oracle_sass:
        return {**base, "certified": False, "reason": "oracle-illegal"}
    if not schema_sass:
        return {**base, "certified": False, "reason": "schema-decode-failed",
                "oracle_sass": norm_sass(oracle_sass)}
    ours, oracle = norm_sass(schema_sass), norm_sass(oracle_sass)
    if ours != oracle:
        return {
            **base, "certified": False, "reason": "render-mismatch",
            "schema_sass": ours, "oracle_sass": oracle,
        }
    quality = witness_quality(variant, ic, oracle)
    receipt = {
        **base,
        "certified": True,
        "contract": FORMAT,
        "schema_sass": ours,
        "oracle_sass": oracle,
        "quality": quality.as_dict(),
        "_rank": (*quality.rank, int(source_priority), int(source_order), int(ic)),
    }
    # A schema-internal clash between producer defaults, attached only after all three gates passed.
    conflicts = default_constraint_conflicts(variant)
    if conflicts:
        receipt["schema_constraint_conflicts"] = conflicts
    return receipt


def select_best(receipts: Iterable[Mapping]) -> dict | None:
    """Choose the cleanest certified receipt; provenance is only a tie-break."""
    accepted = [dict(row) for row in receipts if row.get("certified") is True]
    if not accepted:
        return None
    chosen = min(accepted, key=lambda row: tuple(row.get("_rank") or ()))
    chosen.pop("_rank", None)
    return chosen


def public_receipt(receipt: Mapping) -> dict:
    """Drop private ranking fields and the redundant integer IC."""
    return {key: value for key, value in receipt.items()
            if key not in {"_rank", "ic", "source_priority", "source_order"}}
