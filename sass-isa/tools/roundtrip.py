"""Round-trip harness for the SASS decoder: bytes -> repr -> bytes, bit-exact.

Each real instruction is routed to a schema variant and decoded, and its 128-bit
IC is split into four disjoint regions, each captured as a raw masked value:
CLAIMED (every bit a schema field claims), CONTROL (the scheduling word nvdisasm
drops, bits 105-121), REUSE (122-125) and RESIDUAL (everything else). OR-ing
them back reassembles the IC, so a reconstruction failure is always a harness
or schema bug. The interesting number is the residual size after removing bits
that are constant per variant: the bits the schema does not model but that vary.

The command line (roundtrip_cli.py) turns a kernel's words into editable text and back,
assembles plain SASS files with predicted control words, and checks words against nvdisasm:
`python3 sass-isa/tools/roundtrip.py <schema.json> --help`. docs/assembler.md has examples.
"""
from __future__ import annotations

import itertools
import json
import os
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass

if __name__ == "__main__":
    # roundtrip_cli imports this file as `roundtrip`, which must be this module, not a second copy
    sys.modules.setdefault("roundtrip", sys.modules[__name__])


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import claim_walk as CW  # noqa: E402  (the recursive claimant walker)
import ctrl_fields  # noqa: E402
import schema_decode as SD  # noqa: E402
import synthlib as S  # noqa: E402

MASK128 = (1 << 128) - 1

# The scheduling word nvdisasm drops: stall 105-108, yield 109, wr-barrier
# 110-112, rd-barrier 113-115, wait-mask 116-121. Reuse 122-125 is printed;
# 126-127 fall into the residual.
CONTROL_BITS = set(range(105, 122))
META_BITS = set(range(105, 126))            # control + reuse, never residual

# tests/test_cross_arch_augment.py reads both (its independent control-word check)
control_fields = ctrl_fields.fields_of
control_word = ctrl_fields.word_of

_PRED_RE = re.compile(r"^@(?P<neg>!?)(?P<kind>U?P)(?P<idx>\d+|T)$")


def encode_predicate(pred: str | None) -> int:
    """The 4-bit guard-predicate field of a `@[!][U]P<n|T>` token: bit 3 negates, bits 0..2
    index; unpredicated or unparsable reads as PT (7)."""
    m = _PRED_RE.match(pred.strip()) if pred else None
    if not m:
        return 7
    idx = 7 if m.group("idx") == "T" else int(m.group("idx"))
    return (8 if m.group("neg") == "!" else 0) | (idx & 0x7)


# ---- arch selection ------------------------------------------------------------

_ARCH_RE = re.compile(r"(?:sm_?)?([0-9]+a?)\Z", re.IGNORECASE)


def arch_names(value: str) -> tuple[str, str]:
    """'sm_103a' / 'SM103a' / '103a' -> ('sm_103a', 'SM103a'); ValueError otherwise."""
    match = _ARCH_RE.fullmatch(value.strip())
    if match is None:
        raise ValueError(f"invalid SM architecture: {value!r}")
    body = match.group(1).lower()
    return f"sm_{body}", f"SM{body}"


def arch_token_for_schema(schema_path: str, schema: dict | None = None) -> str:
    """Arch token for a schema: `_meta.arch`, then `_meta.SYNTH_ARCH`, then the top-level
    `arch`, then the path (schemas/<arch>/schema.json), else sm_103a. The gen4 chain writes
    a `_meta` without `arch`, so a copied schema must not fall back to the path alone.
    Same precedence as sass_assemble's `oracle_arch()`."""
    if schema is not None:
        meta = schema.get("_meta") or {}
        for candidate in (meta.get("arch"), meta.get("SYNTH_ARCH"), schema.get("arch")):
            try:
                return arch_names(candidate or "")[0]
            except (AttributeError, ValueError):
                continue
    match = re.search(r"(?:^|/)(sm_[0-9]+a?)(?:/|$)", schema_path.replace("\\", "/").lower())
    return match.group(1) if match else "sm_103a"


def select_arch(arch_token: str) -> str:
    """Select the target for verification and return its nvdisasm spelling."""
    _, cdir = arch_names(arch_token)
    S.set_arch(cdir)
    return cdir


def read_schema(schema_path: str) -> dict:
    with open(schema_path) as f:
        return json.load(f)


# ---- claim accounting ---------------------------------------------------------------

def bit_range(start, length):
    """range(start, start + length), empty for a zero or missing length."""
    if not length:
        return ()
    return range(start, start + length)


def window_bits(windows) -> list:
    """Bits of a `bits` list of [start, len] windows; malformed windows are skipped."""
    out = []
    for w in windows:
        if isinstance(w, list) and len(w) == 2 and w[0] is not None:
            out += list(bit_range(w[0], w[1] or 0))
    return out


def group_bits(g) -> list:
    """Bits of a modifier group: its `bits` windows, else its `start`/`len`."""
    if not g:
        return []
    if "bits" in g:
        return window_bits(g["bits"])
    if g.get("start") is not None:
        return list(bit_range(g["start"], g.get("len", 0)))
    return []


def mask_of(bits) -> int:
    m = 0
    for bit in bits:
        m |= 1 << bit
    return m


def claimed_bits(variant: dict) -> set:
    """Every bit position the schema's fields claim for `variant`, via the one
    recursive walker (tools/claim_walk.py): every kind except `reserved` and
    `container_excess`, which render nothing."""
    return CW.claims_union(variant, CW.DECODER_CLAIM_KINDS)


def silent_bits_mask(variant: dict) -> int:
    """Union of every `silent_bits` window: bits the schema models as legal but
    unrendered, so a pair differing only there is an NVDISASM_TEXT_ALIAS, never
    a defect and never bit-exact. Claim accounting only: verdicts must use
    `silent_bits_mask_pair`, which honors each group's gate (F2FP bit 72 is
    text-lossy under one gate and value-carrying under another)."""
    return mask_of(CW.walk_claims(variant)["silent"])


def silent_bits_mask_pairs(variant: dict, pairs) -> list:
    """Gate-conditional silent masks for many pairs at once. A gated group's
    window counts only when its `emit_when` holds on both words, evaluated by
    `schema_decode.conditional_holds_many`; no verdict means no waiver. Bulk,
    because the selector battery needs thousands of pair verdicts."""
    pairs = list(pairs)
    if not pairs:
        return []
    out = [0] * len(pairs)
    ics = [ic for pair in pairs for ic in pair]
    for g in CW.iter_groups(variant):        # sub-operand and nested groups too
        m = mask_of(window_bits((g or {}).get("silent_bits") or []))
        if not m:
            continue
        when = g.get("emit_when")
        if not when:
            out = [o | m for o in out]
            continue
        try:
            holds = SD.conditional_holds_many(variant, ics, when)
        except Exception:      # noqa: BLE001 - no verdict means no waiver
            continue
        for i in range(len(pairs)):
            if holds[2 * i] and holds[2 * i + 1]:
                out[i] |= m
    return out


def silent_bits_mask_pair(variant: dict, ic_a: int, ic_b: int) -> int:
    """Gate-conditional silent mask for one pair."""
    return silent_bits_mask_pairs(variant, [(ic_a, ic_b)])[0]


def _named_fields(variant: dict):
    """(bits, label, modifier?) for each named field of a variant, in claim order:
    opcode, operands (their bits, sub-operands, flags and modifier groups), modifier
    groups, flags and the guard predicate. `modifier?` marks the fields that pick a
    modifier rather than an operand value or the opcode."""
    op = variant.get("opcode") or {}
    yield bit_range(op.get("start", 0), op.get("len", 0)), "opcode", False
    for i, p in enumerate(variant.get("opcode_parts") or []):
        yield bit_range(p.get("start", 0), p.get("len", 0)), f"opcode_part{i}", False
    for oi, o in enumerate(variant.get("operands") or []):
        yield window_bits(o.get("bits") or []), f"op{oi}[{o.get('kind') or '?'}]", False
        for su in o.get("sub_operands") or []:
            stag = su.get("role") or su.get("kind") or "?"
            yield window_bits(su.get("bits") or []), f"op{oi}.{stag}", False
            yield group_bits(su.get("modifier_group")), f"op{oi}.{stag}.mod", True
        for key in ("reuse", "cnot"):
            if o.get(f"{key}_bit") is not None:
                yield [o[f"{key}_bit"]], f"op{oi}.{key}", True
        for f in o.get("flags") or []:
            if f.get("bit") is not None:
                yield [f["bit"]], f"op{oi}.flag.{f.get('name') or '?'}", True
        yield group_bits(o.get("modifier_group")), f"op{oi}.modgrp", True
        for ei, eg in enumerate(o.get("extra_modifier_groups") or []):
            yield group_bits(eg), f"op{oi}.xmod{ei}", True
        dmb = o.get("desc_mode_bit")
        if isinstance(dmb, dict) and dmb.get("bit") is not None:
            yield [dmb["bit"]], f"op{oi}.desc_mode", True
        gate = CW.direct_bank_gate_bit(o)
        if gate is not None:
            yield [gate], f"op{oi}.direct_bank", True
    for gi, g in enumerate(variant.get("modifier_groups") or []):
        yield group_bits(g), f"modgrp@{g.get('name') or f'modgrp{gi}'}", True
    for f in variant.get("flags") or []:
        if f.get("bit") is not None:
            yield [f["bit"]], f"flag.{f.get('name') or '?'}", True
    p = variant.get("predicate")
    if isinstance(p, dict) and p.get("start") is not None:
        yield bit_range(p["start"], p.get("len", 1)), "pred", True


def bit_labels(variant: dict) -> dict:
    """bit -> label of the claiming field ("op2[R]", "modgrp@dtype", "flag.E",
    "pred"), covering exactly claimed_bits(); used to name residual bits. The first
    label for a bit wins; what the named fields miss is labelled by its claim kind."""
    kinds = CW.walk_claims(variant)
    lab: dict[int, str] = {}
    for bits, name in itertools.chain(((b, n) for b, n, _m in _named_fields(variant)),
                                      ((sorted(kinds[k]), k) for k in CW.DECODER_CLAIM_KINDS)):
        for x in bits:
            if 0 <= x < 128 and x not in lab:
                lab[x] = name
    return lab


def modifier_mask(variant: dict) -> int:
    """Mask of the variant's modifier fields (`_named_fields`' modifier ones)."""
    return mask_of({x for bits, _n, mod in _named_fields(variant) if mod
                    for x in bits if 0 <= x < 128})


def vk_family(vk) -> str:
    """'2084.IMAD_R_R_I_R' -> 'IMAD': opcode plus modifier root, the grouping
    key for ranking residual gaps."""
    if not vk:
        return "<no-variant>"
    body = vk.split(".", 1)[1] if "." in vk else vk
    return body.split("_", 1)[0]


# ---- the repr ---------------------------------------------------------------------

META_MASK = mask_of(META_BITS)
NONMETA_MASK = MASK128 & ~META_MASK
_UNROUTED_RESIDUAL = NONMETA_MASK      # no variant: the whole IC is residual


def claim_masks(variant: dict, vk: str, cache: dict) -> tuple[int, int]:
    """(claimed mask, residual mask) of a variant, memoized in `cache` by vk."""
    masks = cache.get(vk)
    if masks is None:
        claimed = mask_of(claimed_bits(variant))
        masks = cache[vk] = (claimed, NONMETA_MASK & ~claimed)
    return masks


def decode_to_repr(schema: dict, ic: int, route, _variants=None, _claim_cache=None) -> dict:
    """Decode `ic` into a reconstructable repr (see module docstring). `_variants` stands in for
    schema["variants"]; `_claim_cache` is a dict the caller keeps across calls."""
    variants = schema["variants"] if _variants is None else _variants
    claim_cache = {} if _claim_cache is None else _claim_cache
    vk = route(ic)
    if vk is None:
        sass, claimed_mask, residual_mask = None, 0, _UNROUTED_RESIDUAL
    else:
        v = variants[vk]
        claimed_mask, residual_mask = claim_masks(v, vk, claim_cache)
        try:
            sass = SD.decode_ic(v, ic)
        except Exception as e:  # noqa: BLE001 - a decoder bug still reconstructs
            sass = f"<DECODE_ERROR: {type(e).__name__}: {e}>"
    return {
        "vk": vk,
        "sass": sass,
        "control": ctrl_fields.fields_of(ic),
        "reuse_bits": (ic >> 122) & 0xF,
        "claimed_mask": claimed_mask,
        "claimed_val": ic & claimed_mask,
        "residual_mask": residual_mask,
        "residual_val": ic & residual_mask,
    }


def assemble(schema: dict, repr: dict) -> int:
    """Reassemble the 128-bit IC from a decode_to_repr repr: OR of the four
    disjoint regions."""
    ic = repr["claimed_val"] & repr["claimed_mask"]
    ic |= ctrl_fields.word_of(repr["control"])
    ic |= (repr["reuse_bits"] & 0xF) << 122
    ic |= repr["residual_val"] & repr["residual_mask"]
    return ic & MASK128


def jsonl_row(r: dict, ic: int, gold: str) -> dict:
    """One lossless JSON object per instruction: hex 128-bit values, `gold` the
    corpus SASS, `sass` the decoder output."""
    return {
        "ic": f"{ic:032x}",
        "vk": r["vk"],
        "sass": r["sass"],
        "gold": gold,
        "control": r["control"],
        "reuse": r["reuse_bits"],
        "claimed_mask": f"{r['claimed_mask']:032x}",
        "claimed_val": f"{r['claimed_val']:032x}",
        "residual_mask": f"{r['residual_mask']:032x}",
        "residual_val": f"{r['residual_val']:032x}",
    }


# ---- the compact codec (nvrt1) ------------------------------------------------------
# Claimed and residual masks belong to the variant, so a header stores one template
# per variant (its constant bits) and each instruction stores:
#   v  variant key
#   c  [stall, yield, wr_barrier, rd_barrier, wait_mask]
#   u  reuse nibble, bits 122-125                          (omitted when 0)
#   x  ic ^ template over bits 0-104 + 126-127, hex without leading zeros
#                                                          (omitted when 0)
#   s  decoded SASS, for humans only (optional)
#   ic = ((template_value & ~META) ^ payload) | control_word(c) | (u << 122)

def build_templates(variants: dict, route, rows) -> dict:
    """vk -> (const_value, const_mask): bits constant across the variant's rows."""
    ones, zeros = defaultdict(int), defaultdict(int)
    for ic, _g in rows:
        vk = route(ic)
        if vk is not None:
            ones[vk] |= ic
            zeros[vk] |= (~ic) & MASK128
    const = {vk: ~(ones[vk] & zeros[vk]) & MASK128 for vk in ones}
    return {vk: (ones[vk] & const[vk], const[vk]) for vk in ones}


def compact_encode(ic: int, vk, templates: dict) -> dict:
    tval = templates.get(vk, (0, 0))[0] if vk is not None else 0
    payload = (ic ^ tval) & NONMETA_MASK
    row = {"v": vk or "", "c": ctrl_fields.values_of(ic)}
    u = (ic >> 122) & 0xF
    if u:
        row["u"] = u
    if payload:
        row["x"] = f"{payload:x}"
    return row


def compact_decode(row: dict, templates: dict) -> int:
    vk = row.get("v") or None
    tval = templates.get(vk, (0, 0))[0] if vk is not None else 0
    payload = int(row["x"], 16) if row.get("x") else 0
    ctrl = ctrl_fields.word_of_values(row["c"])
    reuse = (row.get("u", 0) & 0xF) << 122
    return (((tval & NONMETA_MASK) ^ payload) | ctrl | reuse) & MASK128


def templates_from_header(header: dict) -> dict:
    """The templates of an nvrt1 header (or `#T` lines): {vk: (value, 0)}."""
    return {vk: (int(h, 16), 0) for vk, h in header["_templates"].items()}


# ---- the simple-operand codec -----------------------------------------------------
# Operands that are one plain R/UR/P/UP/I bit-field (no brackets, subs, flags,
# value tables or modifiers) round-trip their raw value, so the text form's `ops:`
# and kernelbox's recipe graft edit them through their bits.
_SIMPLE_OP_KINDS = {"R", "UR", "P", "UP", "I", "II"}


def _simple_ops(variant):
    """[(kind, start, len, signed)] of a variant's simple operands, in order."""
    out = []
    for o in (variant.get("operands") or []):
        kind = o.get("kind")
        bits = o.get("bits") or []
        if (kind in _SIMPLE_OP_KINDS and len(bits) == 1
                and isinstance(bits[0], list) and len(bits[0]) == 2
                and not o.get("sub_operands") and not o.get("value_table")
                and not o.get("flags") and not o.get("modifier_group")
                and not o.get("constant_post") and not o.get("composite")):
            out.append((kind, bits[0][0], bits[0][1], bool(o.get("imm_signed", True))))
    return out


def _op_render(kind, v, length, signed):
    sentinel = (1 << length) - 1
    if kind == "R":
        return "RZ" if v == sentinel else f"R{v}"
    if kind == "UR":
        return "URZ" if v == sentinel else f"UR{v}"
    if kind in ("P", "UP"):
        pre = "UP" if kind == "UP" else "P"
        if length == 4:
            neg = "!" if (v & 8) else ""
            p = v & 7
            return f"{neg}{pre}T" if p == 7 else f"{neg}{pre}{p}"
        return f"{pre}T" if v == sentinel else f"{pre}{v}"
    if signed and length >= 16 and (v >> (length - 1)) & 1:   # I/II signed
        return f"-0x{(1 << length) - v:x}"
    return f"0x{v:x}"


def _op_parse(kind, tok, length, signed):
    sentinel = (1 << length) - 1
    tok = tok.strip()
    if kind == "R":
        return sentinel if tok == "RZ" else int(tok[1:]) & sentinel
    if kind == "UR":
        return sentinel if tok == "URZ" else int(tok[2:]) & sentinel
    if kind in ("P", "UP"):
        neg = tok.startswith("!")
        t = tok[1:] if neg else tok
        pre = "UP" if kind == "UP" else "P"
        body = t[len(pre):] if t.startswith(pre) else t
        p = 7 if body == "T" else int(body)
        v = (p & 7) | (8 if (length == 4 and neg) else 0)
        return v & sentinel
    return int(tok, 0) & sentinel   # I/II: int() handles 0x.. and -0x..


# ---- hex and the Codec --------------------------------------------------------------
# Arbitrary little-endian 128-bit ints, bit-exact; the CLI's hex commands and tests use
# them (no other tool imports roundtrip for them).

def ic_from_hex(h: str) -> int:
    """32-hex-char little-endian (the nvdisasm --binary order) -> int IC."""
    h = h.strip()
    if h[:2].lower() == "0x":
        h = h[2:]
    if len(h) != 32:
        raise ValueError(f"expected 32 hex chars (16 LE bytes), got {len(h)}: {h!r}")
    return int.from_bytes(bytes.fromhex(h), "little")


def ic_to_hex(ic: int) -> str:
    return (ic & MASK128).to_bytes(16, "little").hex()


def write_words(in_path: str, out_path: str | None, words) -> None:
    """16 little-endian bytes per word to `out_path` (when given), and the count."""
    if out_path:
        with open(out_path, "wb") as of:
            for ic in words:
                of.write(ic.to_bytes(16, "little"))
    n = len(words)
    print(f"assembled {n} instructions from {in_path}"
          + (f" -> {out_path} ({n*16} bytes)" if out_path else ""))


class Codec:
    """Stable bytes<->SASS round-trip codec for one schema. Load once, reuse.

        c = Codec("schema.json")
        r   = c.decode(ic)            # IC int -> reconstructable repr (carries control word)
        ic2 = c.assemble(r)           # repr  -> IC int   (c.assemble(c.decode(ic)) == ic)
        row = c.decode_jsonl(ic)      # IC    -> compact JSONL-ready dict
        txt = c.sass(ic)              # IC    -> decoded SASS string (read-only render)
        v   = c.verify(ic)            # IC    -> {legal, nvdisasm, schema, matches}

    ICs are little-endian 128-bit ints (ic_from_hex / ic_to_hex at the
    boundary); assemble(decode(ic)) == ic for every IC, routed or not."""

    def __init__(self, schema_path: str):
        self.schema = read_schema(schema_path)
        # bound once: another thread's select_arch can move S.ARCH
        self.arch = arch_names(arch_token_for_schema(schema_path, self.schema))[1]
        SD.load_modifier_order_from_schema(self.schema)
        self.route = S.build_router(self.schema)
        self._claim_cache: dict = {}

    def decode(self, ic: int) -> dict:
        return decode_to_repr(self.schema, ic, self.route, _claim_cache=self._claim_cache)

    def assemble(self, repr: dict) -> int:
        return assemble(self.schema, repr)

    def decode_jsonl(self, ic: int, gold: str | None = None) -> dict:
        r = self.decode(ic)
        return jsonl_row(r, ic, gold if gold is not None else (r.get("sass") or ""))

    def sass(self, ic: int) -> str | None:
        return self.decode(ic).get("sass")

    def verify(self, ic: int, arch: str | None = None) -> dict:
        """{legal, nvdisasm, schema, matches} for an IC, via nvdisasm (`oracle_batch`),
        which reports legality correctly even in batches with many rejects. `arch` None is
        this codec's arch."""
        gold = S.oracle_batch([ic], arch=arch or self.arch).get(ic)
        sass = self.sass(ic)
        norm = (lambda s: S.norm_sass(s) if s else s)
        return {"ic": ic_to_hex(ic), "legal": gold is not None,
                "nvdisasm": gold, "schema": sass,
                "matches": gold is not None and norm(sass) == norm(gold)}


if __name__ == "__main__":
    import roundtrip_cli
    raise SystemExit(roundtrip_cli.main(sys.argv))
