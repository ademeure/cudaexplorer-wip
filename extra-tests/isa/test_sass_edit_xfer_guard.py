"""The insert-time transfer guard must classify a UR-target transfer by its
operands, whatever the variant key looks like.

Old-namespace keys spelled the target (`2375.BRA_P_UR_I`); the served gen1
keys do not (`BRA_1947`, operands P, UR, I). A key-spelling test let a
length-changing insert re-encode such a variant's immediate as if it were
the whole branch target."""
import json
from pathlib import Path

ISA = Path(__file__).resolve().parents[2] / "sass-isa"
import sass_edit as SE

UR_MSG = "register/UR-computed transfer"


def _variants(arch="sm_103a"):
    return json.loads((ISA / "schemas" / arch / "schema.json").read_text())["variants"]


def test_ur_target_transfer_is_refused_by_its_operands():
    v = _variants()
    # The served sm_103a schema carries BRA_1947 (P, UR, I): positive control
    # for the clause, with a key that does not spell UR.
    assert "UR" not in "BRA_1947" and [o["kind"] for o in v["BRA_1947"]["operands"]] == ["P", "UR", "I"]
    assert (SE._xfer_refusal("BRA_1947", 0x40, v["BRA_1947"]) or "").startswith(UR_MSG)
    # And every transfer-family variant: refused as UR exactly when it reads a UR.
    fam = [k for k in v if SE._variant_root(k) in SE._XFER_FAMILY]
    assert fam
    for k in fam:
        ur = any(o.get("kind") == "UR" or any(s.get("kind") == "UR" for s in o.get("sub_operands") or [])
                 for o in v[k].get("operands", []))
        msg = SE._xfer_refusal(k, 0, v[k]) or ""
        assert msg.startswith(UR_MSG) == ur, (k, msg)


def test_plain_transfer_passes_and_an_unclassifiable_one_is_refused():
    plain = {"operands": [{"kind": "P"}, {"kind": "I"}]}
    assert SE._xfer_refusal("BRA_0001", 0, plain) is None
    assert (SE._xfer_refusal("BRA_0001", 0, {"operands": [{"kind": "UR"}]}) or "").startswith(UR_MSG)
    # a UR inside a composite operand is still a UR target
    nested = {"operands": [{"kind": "P"}, {"kind": "COMPOSITE", "sub_operands": [{"kind": "UR"}, {"kind": "I"}]}]}
    assert (SE._xfer_refusal("BRA_0001", 0, nested) or "").startswith(UR_MSG)
    # no record: the guard cannot see the target, so it refuses
    assert "fail-closed" in (SE._xfer_refusal("BRA_0001", 0, None) or "")
    # classes owned by the other clauses are unchanged
    assert SE._xfer_refusal("CALL_0343", 0, plain).startswith("subroutine transfer")
    assert SE._xfer_refusal("JMX_094C", 0, plain).startswith("indirect branch")
