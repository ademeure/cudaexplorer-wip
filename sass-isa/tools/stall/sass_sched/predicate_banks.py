"""Recognize exact encoded uniform predicate-bank moves."""

import json
from pathlib import Path

import analyze_deps
import contract_guard
import input_identity
import sass_rw

from .surface import STALL, VERIFY
from . import compiled_own


_SCHEMAS = {}
_VERIFY_ARCHES = frozenset(("sm_100a", "sm_120a", "sm_103a"))

class UniformBankProof:
    """Identify ordinary-predicate edges made by the two full-mask UPR forms."""

    FORMS = {"UR2UP": ("UR2UP_1884", "UR2UP_CONST_UR_I", 0),
             "UP2UR.B3": ("UP2UR_1883", "UP2UR_UR_CONST_UR_I", 1)}
    ORDINARY = frozenset(f"P{i}" for i in range(7))

    def __init__(self, schema):
        self.match = {}
        for form, (key, shape, bank_index) in self.FORMS.items():
            variant = schema["variants"].get(key)
            if (not variant or variant.get("ins_key") != shape or variant.get("route_when")
                    or (variant.get("predicate") or {}).get("kind") != "UP"):
                continue
            operands = variant["operands"]
            if operands[bank_index].get("constant_text") != "UPR":
                continue
            selector = operands[1]["modifier_group"] if bank_index == 0 else variant["modifier_groups"][0]
            if selector["values"].get("3") != "B3" or selector["bits"] != [[76, 1], [77, 1]]:
                continue
            immediate = operands[-1]
            if immediate["bits"] != [[32, 32]]:
                continue
            parts = [*variant["opcode_parts"], {"start": 76, "len": 2, "value": 3},
                     {"start": 32, "len": 32, "value": 255}]
            mask = value = 0
            for part in parts:
                field = ((1 << part["len"]) - 1) << part["start"]
                if mask & field:
                    break
                mask |= field
                value |= part["value"] << part["start"]
            else:
                self.match[form] = (mask, value, key)

    def variant(self, form, word):
        match = self.match.get(form)
        if match is not None:
            mask, value, variant = match
            if word & mask == value:
                return variant

    def diagnose(self, finding, kernel):
        if finding["register"] not in self.ORDINARY:
            return None
        rows = []
        if finding["kind"] in ("raw", "waw"):
            rows.append(("producer", finding["producer"], finding["producer_form"]))
        if finding["kind"] in ("war", "waw"):
            rows.append(("consumer", finding["consumer"], finding["consumer_form"]))
        for side, row, form in rows:
            if row is None:
                continue
            word = (kernel["his"][row] << 64) | kernel["los"][row]
            if variant := self.variant(form, word):
                return {"mechanism": "operand_bank", "side": side, "variant": variant,
                        "encoded_word": f"{word:032x}"}
        return None


def has_candidate(arch, forms):
    return arch in _VERIFY_ARCHES and any(form in UniformBankProof.FORMS for form in forms)


def verify_metas(arch, surface, his, words):
    """Remove only writes to the wrong bank on literal, unchanged compiled words."""
    forms = surface.fsig
    if not has_candidate(arch, forms):
        return None, frozenset()
    if len(words) != len(forms) or not compiled_own.encoded_controls_match(words, his, surface.ctrls):
        return None, frozenset()
    schema = Path(sass_rw.schemas_root()) / arch / "schema.json"
    proof = input_identity.cached(_SCHEMAS, str(schema), _load_proof)
    rows = {}
    for i, (form, word, meta) in enumerate(zip(forms, words, surface.metas)):
        reads, writes, *rest = meta
        if UniformBankProof.ORDINARY.intersection(writes) and proof.variant(form, word):
            rows[i] = (reads, analyze_deps.RegSet(writes) - UniformBankProof.ORDINARY, *rest)
    if not rows:
        return None, frozenset()
    return [rows.get(i, meta) for i, meta in enumerate(surface.metas)], rows.keys()


def _load_proof(data):
    return UniformBankProof(json.loads(data))


def wrong_bank(record, rows):
    return (record.family == VERIFY and record.unit == STALL
            and not isinstance(record.raw, contract_guard.ContractRecord)
            and record.reg in UniformBankProof.ORDINARY
            and ((record.kind in ("raw", "waw") and record.producer in rows)
                 or (record.kind in ("war", "waw") and record.consumer in rows)))


def reconcile(surface, standing, accepted, repaired, rows):
    """Keep old unrelated findings and any finding the corrected walk uncovers."""
    return compiled_own.reconcile(surface, standing, accepted, repaired,
                                  lambda record: wrong_bank(record, rows))
