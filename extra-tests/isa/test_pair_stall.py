"""Tests for sass-isa/tools/stall/pair_stall.py: pairwise stall synthesis and predict.

# na_reason and note assertions use literal strings on purpose. That
# vocabulary is frozen API surface.
"""
import functools
import re
from pathlib import Path

import pytest

SASS_ISA = Path(__file__).resolve().parents[2] / "sass-isa"

import pair_stall
import sass_rw
from pair_stall import (
    PairStallError, build_custom, build_scenarios, normalize_text,
    renumber_disjoint,
)


def _fp(text):
    rw = sass_rw.classify(text)
    return rw.reads | rw.writes


def _by_id(scenarios):
    return {s.id: s for s in scenarios}


_BUNDLE = {}


def _bundle_ok():
    if "ok" not in _BUNDLE:
        try:
            pair_stall.predict_pairs("sm_103a", "FFMA R1, R2, R3, R4",
                                     scenario_ids=("same_indep",))
            _BUNDLE["ok"] = True
        except PairStallError:
            _BUNDLE["ok"] = False
    return _BUNDLE["ok"]


def sched_ok(test):
    """Skip `test` without the scheduler bundle. The probe loads the bundle, so it runs when a
    gated test runs, never in a process that only collects this file."""
    @functools.wraps(test)
    def gated(*a, **kw):
        if not _bundle_ok():
            pytest.skip("sass_sched bundle unavailable")
        return test(*a, **kw)
    return gated


def test_normalize():
    assert normalize_text("@P0 FFMA R1, R2, R3.reuse, R4 ;") == \
        "FFMA R1, R2, R3, R4"
    with pytest.raises(PairStallError):
        normalize_text("")
    with pytest.raises(PairStallError):
        normalize_text("   ")
    with pytest.raises(PairStallError):
        normalize_text("FFMA R1, R2,\nR3, R4")
    with pytest.raises(PairStallError):
        normalize_text("FFMA " + "R1, " * 200 + "R2")


def test_same_indep_disjoint():
    first = "FFMA R4, R8, R12, R16"
    s = build_scenarios(first, ("same_indep",))[0]
    assert s.na_reason is None
    assert not (_fp(first) & _fp(s.second_text))
    assert s.shared_regs == []
    assert s.dep is False


def test_same_dep_edge_exact():
    first = "FFMA R4, R8, R12, R16"
    s = build_scenarios(first, ("same_dep",))[0]
    assert s.na_reason is None
    rw1 = sass_rw.classify(first)
    rw2 = sass_rw.classify(s.second_text)
    assert rw2.reads & rw1.writes == {"R4"}
    assert s.dep_kind == "reg"
    assert s.dep_reg == "R4"
    assert (rw2.reads | rw2.writes) & (rw1.reads | rw1.writes) == {"R4"}
    assert s.shared_regs == ["R4"]


def test_r1_r10_no_aliasing():
    first = "FFMA R1, R10, R100, R4"
    s = build_scenarios(first, ("same_indep",))[0]
    ops = sass_rw.parse_inst(s.second_text)[4]
    toks = sass_rw.operand_reg_tokens(ops)
    assert len(toks) == 4
    assert not (_fp(first) & _fp(s.second_text))


def test_wide_alignment():
    first = "DFMA R4, R6, R8, R10"        # footprint R4..R11 (all pairs)
    text, mapping = renumber_disjoint(
        first, pair_stall._footprint(sass_rw.classify(first)))
    assert mapping
    active = _fp(text)
    for (kind, _base), new in mapping.items():
        assert new % 4 == 0
        assert f"{kind}{new}" in active
        assert f"{kind}{new + 1}" in active
    assert not (_fp(first) & active)
    # Renumbering keeps IMAD.WIDE's 64-bit addend pair intact.
    iw = "IMAD.WIDE R4, R6, R7, R8"
    t2, m2 = renumber_disjoint(
        iw, pair_stall._footprint(sass_rw.classify(iw)))
    rw2 = sass_rw.classify(t2)
    nb = m2[("R", 8)]
    assert f"R{nb}" in rw2.reads and f"R{nb + 1}" in rw2.reads


def test_predicated_first_guard_stripped():
    first = "@P0 FFMA R1, R2, R3, R4 ;"
    for s in build_scenarios(first):
        assert s.first_text == "FFMA R1, R2, R3, R4"
        assert "@P0" not in s.first_text
        assert "P0" not in _fp(s.first_text)
        assert s.na_reason is None
        assert "@P0" not in s.second_text
        assert "P0" not in _fp(s.second_text)


def test_no_dest_store():
    first = "STG.E desc[UR6][R2.64], R4"
    by = _by_id(build_scenarios(first))
    for sid in ("same_dep", "fma_dep", "lop3_dep"):
        assert by[sid].na_reason == "no register destination"
        assert by[sid].second_text is None
    fi = by["fma_indep"]
    assert fi.na_reason is None
    assert not (_fp(first) & _fp(fi.second_text))   # UR6/UR7,R2,R3,R4 avoided


def test_desc_ur_operands():
    first = "LDG.E R4, desc[UR6][R8.64]"
    by = _by_id(build_scenarios(first, ("fma_indep", "fma_dep",
                                        "same_indep")))
    fi = by["fma_indep"]
    assert not (_fp(first) & _fp(fi.second_text))
    fd = by["fma_dep"]
    assert fd.dep_kind == "reg" and fd.dep_reg == "R4"
    assert "R4" in sass_rw.classify(fd.second_text).reads
    si = by["same_indep"]
    assert re.search(r"desc\[UR\d+\]\[R\d+\.64\]", si.second_text)
    assert not (_fp(first) & _fp(si.second_text))


def test_pred_dest_guard_route():
    first = "ISETP.GE.AND P0, PT, R2, R3, PT"       # writes {P0}
    by = _by_id(build_scenarios(first, ("fma_dep", "same_dep")))
    fd = by["fma_dep"]
    assert fd.na_reason is None
    assert fd.dep_kind == "guard"
    assert fd.second_text.startswith("@P0 ")
    assert fd.shared_regs == ["P0"]
    sd = by["same_dep"]
    assert sd.na_reason is None      # only P0 is written, so the guard route runs
    assert "P0" in sass_rw.classify(sd.second_text).reads


def test_lop3_p_form_prefers_reg_dest():
    first = "LOP3.LUT P1, R2, R3, R4, R5, 0x0, PT"  # writes {P1, R2}
    by = _by_id(build_scenarios(first, ("same_dep", "fma_dep", "lop3_dep")))
    for sid in ("same_dep", "fma_dep", "lop3_dep"):
        s = by[sid]
        assert s.na_reason is None
        assert s.dep_kind == "reg"
        assert s.dep_reg == "R2"                    # reg-file dest, not P1


def test_rz_dest_discarded():
    first = "LOP3.LUT P0, RZ, R2, R3, R4, 0xc0, !PT"
    by = _by_id(build_scenarios(first, ("fma_dep", "same_indep")))
    fd = by["fma_dep"]                              # reg dest RZ ⇒ dest = P0
    assert fd.dep_kind == "guard"
    assert fd.second_text.startswith("@P0 ")
    si = by["same_indep"]
    assert si.second_text.count("RZ") == 1          # sentinels never rewritten
    assert si.second_text.count("PT") == 1


def test_deny_family():
    by = _by_id(build_scenarios("BRA 0x100"))
    for sid in ("same_dep", "fma_dep", "lop3_dep"):
        assert by[sid].na_reason == ("control/synchronization instruction — "
                                     "dependency synthesis not meaningful")
    for sid in ("same_indep", "fma_indep", "lop3_indep"):
        s = by[sid]
        assert s.na_reason is None
        assert s.note == ("control-flow/synchronization first instruction — "
                          "independent pairing shown for issue spacing only")


def test_imm_only_same_dep_na():
    first = "MOV R4, 0x7f800000"
    by = _by_id(build_scenarios(first, ("same_dep", "fma_dep")))
    assert by["same_dep"].na_reason == \
        "follower has no compatible register source operand"
    fd = by["fma_dep"]
    assert fd.na_reason is None
    assert fd.dep_kind == "reg" and fd.dep_reg == "R4"


def test_custom_verbatim():
    first = "FFMA R4, R8, R12, R16"
    second = "IADD3 R10, R4, R6, RZ"
    v = build_custom(first, second, None)
    assert v.second_text == second
    assert v.shared_regs == ["R4"]
    assert v.dep is None
    assert v.dep_kinds == ["RAW"]
    ind = build_custom(first, second, False)
    assert not (_fp(first) & _fp(ind.second_text))
    d = build_custom(first, second, True)
    assert (_fp(first) & _fp(d.second_text)) == {"R4"}
    assert d.dep_kind == "reg" and d.dep_reg == "R4"


def test_unknown_class_na():
    text = "TEX.SCR.LL R4, R6, R8, R10, 0x0, 0x5d, 2D, 0x1"
    if not sass_rw.classify(text).unknown:
        pytest.skip("analytic table classifies this TEX cleanly")
    for s in build_scenarios(text):
        assert s.na_reason == "operand roles not classified"
        assert s.second_text is None


def test_custom_guarded_all_modes():
    first = "ISETP.GE.AND P3, PT, R2, R3, PT"      # writes P3
    second = "@!P3 FFMA R20, R24, R28, R32"
    # dep=None keeps the guard, because it is a real RAW edge.
    v = build_custom(first, second, None)
    assert v.second_text == "@!P3 FFMA R20, R24, R28, R32"
    assert "P3" in v.shared_regs
    assert v.dep_kinds == ["RAW"]
    # dep=False renumbers the guard predicate and keeps its polarity.
    i = build_custom(first, second, False)
    assert i.na_reason is None
    m = sass_rw.GUARD_RE.match(i.second_text)
    assert m and m.group(1) == "!"
    assert not (_fp(first) & _fp(i.second_text))
    assert i.shared_regs == [] and i.dep_kinds == []
    # dep=True reg route: the injected edge is the only edge.
    d = build_custom("FFMA R4, R8, R12, R16", second, True)
    assert d.na_reason is None
    assert d.dep_kind == "reg" and d.dep_reg == "R4"
    assert sass_rw.GUARD_RE.match(d.second_text)
    assert (_fp("FFMA R4, R8, R12, R16") & _fp(d.second_text)) == {"R4"}
    assert d.dep_kinds == ["RAW"]
    # dep=True guard route patches the existing guard. It never stacks a second one.
    g = build_custom("ISETP.GE.AND P0, PT, R2, R3, PT",
                     "@!P3 MOV R20, 0x1", True)
    assert g.na_reason is None
    assert g.dep_kind == "guard" and g.dep_reg == "P0"
    assert g.second_text.startswith("@!P0 ")
    assert g.second_text.count("@") == 1
    assert g.dep_kinds == ["RAW"]


def test_custom_unknown_follower_forced_na():
    text = "TEX.SCR.LL R4, R6, R8, R10, 0x0, 0x5d, 2D, 0x1"
    if not sass_rw.classify(text).unknown:
        pytest.skip("analytic table classifies this TEX cleanly")
    first = "FFMA R4, R8, R12, R16"
    # A forced mode claims a guarantee, so unclassified roles must refuse.
    for dep in (True, False):
        r = build_custom(first, text, dep)
        assert r.na_reason == "operand roles not classified"
        assert r.second_text is None
    # Verbatim claims nothing, so it is allowed, but dep_kinds stays None.
    v = build_custom(first, text, None)
    assert v.na_reason is None and v.second_text == text
    assert v.dep_kinds is None


def test_dep_kinds_alias_heavy():
    # The dest R0 is also a source, so the group carries RAW, WAW and WAR.
    s = build_scenarios("IADD3 R0, P0, R0, 0x0, R0", ("same_dep",))[0]
    assert s.na_reason is None
    assert s.dep_kinds == ["RAW", "WAW", "WAR"]
    assert s.note == pair_stall.NOTE_RAW_WAW_WAR
    rw1 = sass_rw.classify(s.first_text)
    rw2 = sass_rw.classify(s.second_text)
    assert rw2.reads & rw1.writes       # RAW
    assert rw2.writes & rw1.writes      # WAW
    assert rw2.writes & rw1.reads       # WAR
    c = build_scenarios("FFMA R4, R8, R12, R16", ("same_dep",))[0]
    assert c.dep_kinds == ["RAW"] and c.note is None


def test_indep_empty_intersection_postcondition():
    # The implicit PR bank has no token, so it can never be renumbered
    # disjoint. The scenario must refuse instead.
    for first in ("P2R R1, PR, R3, R4", "R2P PR, R3, R4"):
        s = build_scenarios(first, ("same_indep",))[0]
        assert s.na_reason == pair_stall.NA_IMPLICIT_OVERLAP
        assert s.second_text is None
    # Every indep scenario that is not N/A ships an empty RW intersection.
    firsts = ("FFMA R4, R8, R12, R16", "P2R R1, PR, R3, R4",
              "R2P PR, R3, R4", "LDG.E R4, desc[UR6][R8.64]",
              "IADD3 R0, P0, R0, 0x0, R0", "MOV R4, 0x7f800000")
    for first in firsts:
        for s in build_scenarios(first, ("same_indep", "fma_indep",
                                         "lop3_indep")):
            if s.na_reason is not None:
                continue
            assert not (_fp(s.first_text) & _fp(s.second_text))
            assert s.shared_regs == [] and s.dep_kinds == []
    c = build_custom("P2R R1, PR, R3, R4", "P2R R20, PR, R24, R28", False)
    assert c.na_reason == pair_stall.NA_IMPLICIT_OVERLAP
    c2 = build_custom("MOV R4, 0x7f800000", "P2R R20, PR, R24, R28", False)
    assert c2.na_reason is None                      # honestly disjoint
    assert not (_fp(c2.first_text) & _fp(c2.second_text))


@sched_ok
def test_predict_ffma_pair_numbers():
    p = pair_stall.predict_pairs("sm_103a", "FFMA R4, R8, R12, R16")
    assert p["ok"] is True
    assert [r["id"] for r in p["results"]] == list(pair_stall.SCENARIO_IDS)
    assert p["modes"][:2] == ["conservative", "risky"]
    by = {r["id"]: r for r in p["results"]}
    assert by["same_indep"]["stalls"][0] == 1
    # The dep number depends on the installed floor tier, so pin the
    # invariants: dependent >= independent, <= the cap, >= exact.
    sd = by["same_dep"]
    assert 1 <= sd["stalls"][0] <= 15
    assert sd["stalls"][0] >= by["same_indep"]["stalls"][0]
    assert sd["dep_kinds"] == ["RAW"]
    assert by["same_indep"]["dep_kinds"] == []
    if sd["stalls_exact"] is not None:
        assert sd["stalls"][0] >= sd["stalls_exact"][0]
    for r in p["results"]:
        assert r["na_reason"] is None
        assert all(0 <= x <= 15 for x in r["stalls"])
        assert all(0 <= x <= 15 for x in r["stalls_risky"])
        if r["stalls_exact"] is not None:
            assert r["stalls_exact"][0] <= r["stalls"][0]


@sched_ok
def test_predict_arbitrary_follower():
    p = pair_stall.predict_pairs("sm_103a", "FFMA R4, R8, R12, R16",
                                 second_text="IADD3 R10, R4, R6, RZ",
                                 dep=None)
    assert [r["id"] for r in p["results"]] == ["custom"]
    r = p["results"][0]
    assert r["shared_regs"] == ["R4"]
    assert r["stalls"] is not None and len(r["stalls"]) == 2


@sched_ok
def test_unsupported_arch():
    with pytest.raises(PairStallError) as ei:
        pair_stall.predict_pairs("sm_999", "FFMA R1, R2, R3, R4")
    assert ei.value.unavailable is True


def _attached_ffma():
    p = pair_stall.predict_pairs("sm_103a", "FFMA R4, R8, R12, R16")
    return pair_stall.attach_evidence(p, "sm_103a")


def _schema_samples(base_name):
    import json
    path = SASS_ISA / "schemas" / "sm_103a" / "schema.json"
    if not path.exists():
        pytest.skip("sm_103a schema unavailable")
    key = f"_samples_{base_name}"
    if key not in _BUNDLE:
        if "_schema" not in _BUNDLE:
            with open(path) as f:
                _BUNDLE["_schema"] = json.load(f)
        variants = _BUNDLE["_schema"].get("variants") or {}
        _BUNDLE[key] = {vk: v.get("sample_disasm") or ""
                       for vk, v in variants.items()
                       if v.get("base_name") == base_name}
    if not _BUNDLE[key]:
        pytest.skip(f"no {base_name} variants in the sm_103a schema")
    return _BUNDLE[key]


@sched_ok
def test_evidence_pins_engine():
    # Evidence comes from the engine's own ledger. A tampered number gets
    # evidence_error, not a story.
    p = _attached_ffma()
    assert p["data_provenance"]["attest_arch"] == "sm_103a"
    assert isinstance(p["data_provenance"]["floors_present"], bool)
    for r in p["results"]:
        assert r["na_reason"] is None
        assert r["evidence_error"] is None
        ev = r["evidence"]
        assert ev is not None
        for col in ("cons", "risky", "exact"):
            blk = ev[col]
            assert blk is not None
            assert blk["level"] in pair_stall.EVIDENCE_LEVELS
        assert ev["risky"]["derived"] is True
        assert ev["cons"]["derived"] is False
    assert _attached_ffma() == p
    # A tampered number fails closed on that scenario only.
    p3 = pair_stall.predict_pairs("sm_103a", "FFMA R4, R8, R12, R16")
    p3["results"][1]["stalls"][0] += 1              # same_dep
    p3 = pair_stall.attach_evidence(p3, "sm_103a")
    bad = p3["results"][1]
    assert bad["evidence_error"] is not None
    assert bad["evidence"] is None
    for r in p3["results"]:
        if r["id"] != "same_dep":
            assert r["evidence_error"] is None
            assert r["evidence"] is not None


@sched_ok
def test_evidence_cap_vs_measured():
    # One scenario can carry "cap" for cons and "measured" for exact at once.
    tbl_c = pair_stall._scheduler("sm_103a", "conservative")._tbl
    tbl_x = pair_stall._scheduler("sm_103a", "exact")._tbl
    p = _attached_ffma()
    sd = {r["id"]: r for r in p["results"]}["same_dep"]
    ev = sd["evidence"]
    pfl = getattr(tbl_c, "pair_floors", None)
    floors_empty = pfl is None or not any(
        k[0] == "sm_103a" for k in pfl.full["raw"])
    if floors_empty:
        assert ev["cons"]["level"] == "cap"
        assert p["data_provenance"]["floors_present"] is False
    else:
        # Mined floors can make the conservative bind a measured claim, so
        # any level is legal here except "unresolved".
        assert ev["cons"]["level"] in pair_stall.EVIDENCE_LEVELS
        assert ev["cons"]["level"] != "unresolved"
    # A pair can be keyed under several rung spellings. Ask whether it is
    # present under any of them, not whether one encoding is used.
    rungs = ("FFMA|R|FFMA", "FFMA|FFMA")
    present = [k for k in rungs if k in tbl_x.raw_pair]
    measured = ev["exact"]["level"].startswith("measured")
    if ev["exact"]["key"] == "silicon:measured":
        import silicon_rules
        cell = silicon_rules.raw_evidence("sm_103a", "FFMA", "FFMA")
        assert "%s cycles" % cell["cycles"] in ev["exact"]["detail"]
        assert ev["exact"]["proxy_consumer"] is None
        assert ev["exact"]["level"] == "law"
    else:
        assert measured == bool(present)
    if measured:
        assert ev["exact"]["key"] in [f"raw_pair[{k}]" for k in present]
        assert ev["exact"]["key_drops"] == []
        assert ev["exact"]["binding_layer"] == "dep:raw"
        # A kind-exact row earns "measured-mnemonic". The two-part row pools
        # the operand kind away, so it earns only "measured-sig".
        kind_exact = ev["exact"]["key"] == "raw_pair[FFMA|R|FFMA]"
        assert ev["exact"]["level"] == (
            "measured-mnemonic" if kind_exact else "measured-sig")


@sched_ok
def test_silicon_mov_proxy_keeps_its_actual_consumer():
    p = pair_stall.attach_evidence(pair_stall.predict_pairs(
        "sm_103a", "HADD2.F32 R4, -RZ, R8.H0_H0", scenario_ids=("lop3_dep",)), "sm_103a")
    ev = p["results"][0]["evidence"]["exact"]
    assert ev["key"] == "silicon:MOV-proxy"
    assert ev["proxy_consumer"] == "MOV"
    assert "MOV-derived LOP3 estimate" in ev["detail"]


@sched_ok
def test_rung_reader_matches_engine():
    # The ladder mirror must agree with the engine's own raw_latency.
    import random
    for mode in ("conservative", "exact"):
        tbl = pair_stall._scheduler("sm_103a", mode)._tbl
        rng = random.Random(0)
        keys = sorted(tbl.raw_pair)
        sample = keys if len(keys) <= 200 else rng.sample(keys, 200)
        mismatches = []
        for k in sample:
            parts = k.split("|")
            if len(parts) == 3:
                pj, kind, ck = parts
                if kind not in ("R", "UR", "P", "UP"):
                    continue
            elif len(parts) == 2:
                (pj, ck), kind = parts, "R"
            else:
                continue
            got = pair_stall._raw_rung(tbl, pj, ck, kind)["value"]
            want = tbl.raw_latency(pj, ck, kind)
            if got != want:
                mismatches.append((k, got, want))
        for j in range(50):                     # absent pairs -> default rung
            pj, ck = f"NOPE{j}", f"NADA{j}"
            got = pair_stall._raw_rung(tbl, pj, ck, "R")["value"]
            want = tbl.raw_latency(pj, ck, "R")
            if got != want:
                mismatches.append((f"{pj}|R|{ck}", got, want))
        assert mismatches == []


def test_key_drops():
    # Sig granularity drops the non-salient modifier tokens only. WIDE is salient.
    assert pair_stall._sig_drops("IMAD.MOV.U32 R1, R2, 0x0, R4") == \
        ["MOV", "U32"]
    assert "WIDE" not in pair_stall._sig_drops("IMAD.WIDE R4, R6, R7, R8")
    assert pair_stall._sig_drops("FFMA R1, R2, R3, R4") == []
    assert pair_stall._merged_drops("IMAD.MOV.U32 R1, R2, 0x0, R4",
                                    "IMAD.MOV.U32 R64, R1, 0x0, R76") == \
        ["MOV", "U32"]


@sched_ok
def test_spread_ffma_imad():
    # Spread runs the engine per distinct sample text. Key dedup is unsound.
    sp = pair_stall.opcode_spread("sm_103a", _schema_samples("FFMA"))
    assert sp["opcode"] == "FFMA"
    si = sp["per_scenario"]["same_indep"]
    assert si["cons"] is not None and si["cons"]["varies"] is False
    assert si["exact"] is not None and si["exact"]["varies"] is False
    imad = _schema_samples("IMAD")
    spi = pair_stall.opcode_spread("sm_103a", imad)
    assert spi["n_variants"] == len(imad)
    assert 0 < spi["n_texts"] <= spi["n_variants"]
    sd = spi["per_scenario"]["same_dep"]["exact"]
    # IMAD.U32 dep is 4 cycles, IMAD.HI.U32 dep is 6.
    assert sd["varies"] is True
    assert sd["min"] < sd["max"]
    assert (sd["min"], sd["max"]) == (4, 6)
    assert sd["min_vk"] in imad and sd["max_vk"] in imad
    sdc = spi["per_scenario"]["same_dep"]["cons"]
    assert sdc is not None


def test_attest_join():
    # IMAD_0227 is opcode 551 on the promoted sm_103a tree, the variant the
    # assembler picks for this text (the retired tree's 551.IMAD_R_R_R_R).
    j = pair_stall._attest_join("sm_103a", "IMAD_0227",
                                "IMAD.HI.U32 R1, P2, R3, R4, R5")
    if not j["available"]:
        pytest.skip("sm_103a corpus_attest.json absent")
    assert j["combo"] == "HI.U32"
    assert j["combo_attested"] is True and j["combo_rows"] > 0
    assert j["variant_attested"] is True and j["variant_rows"] > 0
    j2 = pair_stall._attest_join("sm_103a", None, "FFMA R1, R2, R3, R4")
    assert j2["available"] is True and j2["combo"] == ""
    assert j2["variant_attested"] is None and j2["combo_rows"] is None
    j3 = pair_stall._attest_join("sm_103a", "IMAD_0227",
                                 "IMAD.HI.U32 R1, P2, R3, R4, R5",
                                 root="/nonexistent/attest-root")
    assert j3["available"] is False
    for f in ("variant_attested", "variant_rows", "combo",
              "combo_attested", "combo_rows"):
        assert j3[f] is None


def test_the_diff_asks_for_the_python_scheduler_under_the_rust_switch(monkeypatch):
    """schedule_kernel_diff runs on Python only. Under SASS_SCHED_RS=1 the Rust shell refuses it, and the call
    policy the diff sets around its second leg would never reach Rust, so pair_stall asks for the full Python
    Scheduler before any call."""
    import sass_sched
    asked = []

    class StandIn:
        def __init__(self, arch, mode="conservative", python=False, **kw):
            asked.append(python)

    monkeypatch.setenv("SASS_SCHED_RS", "1")
    monkeypatch.setattr(sass_sched, "Scheduler", StandIn)
    monkeypatch.setattr(pair_stall, "_SCHEDULERS", {})
    monkeypatch.setattr(pair_stall, "_SCHED_ARCH_LRU", [])
    pair_stall._scheduler("sm_120a", "conservative")
    assert asked == [True]
