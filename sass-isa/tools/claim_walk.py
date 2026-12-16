"""The recursive claimant walker: which bits a variant's fields claim, and under which kind of
claim.

Three consumers (roundtrip.claimed_bits, frontier.factors.bit_partition, Rust
audit::coverage::collect_claimed_bits) used to walk operands one level deep, each differently: a
sub-operand's groups, flags and decorations were claimed by nobody (279 groups across the shipped
schemas). This returns the claim set per kind and each consumer composes the kinds it means.
Container excess (a parent window beyond its subs, e.g. UTMASTG desc [[40,8]] over a UR sub
[[40,6]]) is rendered by nothing: roundtrip excludes it, the frontier counts it.
"""

from __future__ import annotations

# Every claim kind; consumers name the kinds they mean.
CLAIM_KINDS = (
    "opcode",
    "predicate",
    "reserved",
    "value",  # Subs authoritative.
    "container_excess",  # Parent container bits beyond their subs.
    "group",  # Every location, any depth.
    "silent",  # Group `silent_bits`.
    "gate",
    "flag",
    "deco",  # cnot / abs / neg / reuse.
    "desc",  # desc_mode_bit + single-clause direct_bank_as_ur gate.
    "reuse_gate",
)

# Group containers a holder may carry.
_GROUP_LIST_KEYS = ("modifier_groups", "extra_modifier_groups")
_DECO_KEYS = ("cnot_bit", "abs_bit", "neg_bit", "reuse_bit")


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def window_bits(wins) -> set:
    """Bits of a window list; `{"start", "len"}` entries too (Rust add_window_set)."""
    out = set()
    if not isinstance(wins, (list, tuple)):
        return out
    for w in wins:
        if isinstance(w, (list, tuple)) and len(w) == 2 \
                and _is_int(w[0]) and _is_int(w[1]) and w[0] >= 0 and w[1] > 0:
            out.update(range(w[0], w[0] + w[1]))
        elif isinstance(w, dict) and _is_int(w.get("start")) \
                and _is_int(w.get("len")) and w["start"] >= 0 and w["len"] > 0:
            out.update(range(w["start"], w["start"] + w["len"]))
    return out


def _record_bits(rec) -> set:
    """Bits of a record from `bits` or `start`/`len`. A non-empty `bits` wins even if malformed, as
    Rust add_record_bits does."""
    if not isinstance(rec, dict):
        return set()
    wins = rec.get("bits")
    if isinstance(wins, (list, tuple)) and len(wins) > 0:
        return window_bits(wins)
    if _is_int(rec.get("start")) and _is_int(rec.get("len")) \
            and rec["start"] >= 0 and rec["len"] > 0:
        return set(range(rec["start"], rec["start"] + rec["len"]))
    return set()


record_bits = _record_bits


def direct_bank_gate_bit(holder):
    """The bit a single-clause `direct_bank_as_ur` law gates on, or None. The decoder reads it and
    the assembler writes it, so it is a claim. Multi-clause laws and a plain `false` give None."""
    cl = (holder or {}).get("direct_bank_as_ur")
    if not isinstance(cl, list) or len(cl) != 1 or not isinstance(cl[0], dict):
        return None
    bit = cl[0].get("bit")
    return bit if _is_int(bit) and 0 <= bit < 128 else None


def iter_groups(variant):
    """Every modifier group at any holder depth (a one-level walk skips 279 shipped sub-operand
    groups)."""
    def holder(h):
        if not isinstance(h, dict):
            return
        g = h.get("modifier_group")
        if isinstance(g, dict):
            yield g
        for key in _GROUP_LIST_KEYS:
            for gg in h.get(key) or []:
                if isinstance(gg, dict):
                    yield gg
        for su in h.get("sub_operands") or []:
            yield from holder(su)

    if not isinstance(variant, dict):
        return
    yield from holder(variant)
    for o in variant.get("operands") or []:
        yield from holder(o)


def _walk_group(g, out):
    """Value windows plus `silent_bits` and the `emit_when` context field."""
    if not isinstance(g, dict):
        return
    out["group"] |= _record_bits(g)
    out["silent"] |= window_bits(g.get("silent_bits"))
    for cl in g.get("emit_when") or []:
        if not isinstance(cl, dict):
            continue
        out["gate"] |= window_bits(cl.get("field"))
        if _is_int(cl.get("bit")):
            out["gate"].add(cl["bit"])


def _walk_groups_of(holder, out):
    _walk_group(holder.get("modifier_group"), out)
    for key in _GROUP_LIST_KEYS:
        for g in holder.get(key) or []:
            _walk_group(g, out)


def _walk_flags_of(holder, out):
    for f in holder.get("flags") or []:
        if not isinstance(f, dict):
            continue
        if _is_int(f.get("bit")):
            out["flag"].add(f["bit"])
        out["flag"] |= window_bits(f.get("bits"))
        for key in ("when_bit_set", "when_bit_clear"):
            if _is_int(f.get(key)):
                out["gate"].add(f[key])
        for clause in f.get("emit_when") or []:
            if not isinstance(clause, dict):
                continue
            field = clause.get("field") or []
            if field and isinstance(field[0], int):
                field = [field]
            out["gate"] |= window_bits(field)
            if _is_int(clause.get("bit")):
                out["gate"].add(clause["bit"])


def _walk_holder(holder, out) -> set:
    """Claim one operand or sub-operand recursively -> its own value bits (its subs' windows, else
    its own)."""
    if not isinstance(holder, dict):
        return set()

    sub_bits = set()
    subs = holder.get("sub_operands") or []
    for su in subs:
        sub_bits |= _walk_holder(su, out)

    own = _record_bits(holder)
    if subs and sub_bits:
        # Subs are the render authority; the surplus is its own kind.
        out["container_excess"] |= own - sub_bits
        out["value"] |= sub_bits
        value_bits = sub_bits
    else:
        out["value"] |= own
        value_bits = own

    _walk_groups_of(holder, out)
    for key in _DECO_KEYS:
        if _is_int(holder.get(key)):
            out["deco"].add(holder[key])
    _walk_flags_of(holder, out)
    dmb = holder.get("desc_mode_bit")
    if isinstance(dmb, dict) and _is_int(dmb.get("bit")):
        out["desc"].add(dmb["bit"])
    elif _is_int(dmb):
        out["desc"].add(dmb)
    gb = direct_bank_gate_bit(holder)
    if gb is not None:
        out["desc"].add(gb)
    return value_bits


def walk_claims(variant) -> dict:
    """{kind: set(bit)}, bits clamped to 0..127."""
    out = {k: set() for k in CLAIM_KINDS}
    if not isinstance(variant, dict):
        return out

    out["opcode"] |= _record_bits(variant.get("opcode"))
    for p in variant.get("opcode_parts") or []:
        out["opcode"] |= _record_bits(p)
    p = variant.get("predicate")
    if isinstance(p, dict) and _is_int(p.get("start")):
        ln = p.get("len")
        out["predicate"] |= set(range(p["start"],
                                      p["start"] + (ln if _is_int(ln) and ln > 0
                                                    else 1)))
    for r in variant.get("reserved_bits") or []:
        out["reserved"] |= _record_bits(r)

    for o in variant.get("operands") or []:
        _walk_holder(o, out)

    _walk_groups_of(variant, out)
    _walk_flags_of(variant, out)
    if _is_int(variant.get("reuse_gate_bit")):
        out["reuse_gate"].add(variant["reuse_gate_bit"])

    for k in out:
        out[k] = {b for b in out[k] if 0 <= b < 128}
    return out


def claims_union(variant, kinds=CLAIM_KINDS) -> set:
    """Union of the named kinds."""
    walked = walk_claims(variant)
    out = set()
    for k in kinds:
        out |= walked[k]
    return out


# roundtrip.claimed_bits: everything the decoder reads, minus `reserved` (accounted separately) and
# `container_excess` (rendered by nothing).
DECODER_CLAIM_KINDS = tuple(k for k in CLAIM_KINDS
                            if k not in ("reserved", "container_excess"))

# factors.bit_partition: every named field, container excess included; it subtracts
# opcode/reserved/control itself.
FRONTIER_FIELD_KINDS = CLAIM_KINDS
