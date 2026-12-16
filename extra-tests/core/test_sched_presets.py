"""rsi_core.sched_presets: the one table of scheduling presets every package reads
(docs/sched/SCHED_MODES.md, decided 2026-10-18)."""
import pytest

from rsi_core import sched_presets as sp


def test_the_default_is_nvidia_mimicry_and_keeps_nvidia_s_contract():
    s = sp.parse(sp.DEFAULT)
    assert (s.spelling, s.engine, s.label, s.lowerings) == ("nvidia_mimicry", "nvidia_mimicry", None, ())
    assert sp.spellings()[0] == sp.DEFAULT


@pytest.mark.parametrize("old, new, engine", [
    ("exact_safe", "nvidia_mimicry", "nvidia_mimicry"),
    ("nvidia_safe", "nvidia_mimicry", "nvidia_mimicry"),
    ("exact_safe_nocap", "nvidia_mimicry_nocap", "nvidia_mimicry_nocap"),
    ("unsafe_measured", "nvidia_mimicry+rows", "unsafe_measured"),
    ("exact_fast", "nvidia_mimicry+throughput", "exact_fast"),
])
def test_an_old_name_runs_as_its_new_spelling_and_says_how_it_was_typed(old, new, engine):
    s = sp.parse(old)
    assert (s.spelling, s.engine, s.alias) == (new, engine, old)
    assert s.report("edit")["spelled"] == old
    assert sp.parse(new).engine == engine
    assert sp.canonical(old) == new


@pytest.mark.parametrize("spelling, label", [
    ("nvidia_mimicry", None), ("conservative", None), ("exact", "unverified"),
    ("ultraslow", "diagnostic"), ("hardware", "below_contract"),
    ("nvidia_mimicry+rows", "below_contract"), ("nvidia_mimicry+throughput", "below_contract"),
])
def test_every_lowering_carries_the_below_contract_label(spelling, label):
    s = sp.parse(spelling)
    assert s.label == label
    assert bool(s.lowerings) == (label == "below_contract")


def test_products_offer_neither_the_diagnostic_nor_the_nocap_preset():
    offered = sp.spellings()
    assert "ultraslow" not in offered and "nvidia_mimicry_nocap" not in offered
    assert {"ultraslow", "nvidia_mimicry_nocap"} <= set(sp.spellings(product=False))
    assert sp.spellings(lowerings=False) == ("nvidia_mimicry", "conservative", "conservative_edits", "exact")


@pytest.mark.parametrize("spelling", ["hardware+rows", "conservative+rows", "nvidia_mimicry+rows+throughput",
                                      "exact+throughput"])
def test_a_combination_the_scheduler_has_never_run_refuses(spelling):
    with pytest.raises(sp.SchedSpellingError, match="does not compose yet"):
        sp.parse(spelling)


@pytest.mark.parametrize("spelling, words", [
    ("fast", "unknown scheduling preset 'fast'"), ("", "unknown scheduling preset ''"),
    ("nvidia_mimicry+lift", "unknown option +lift"),
])
def test_an_unknown_spelling_names_what_would_run(spelling, words):
    with pytest.raises(sp.SchedSpellingError) as exc:
        sp.parse(spelling)
    assert words in str(exc.value)
    assert "nvidia_mimicry" in str(exc.value)


def test_a_caller_limits_what_it_runs_and_says_where():
    with pytest.raises(sp.SchedSpellingError) as exc:
        sp.parse("hardware", allowed=sp.spellings(lowerings=False), where="an inline_sass request")
    assert "for an inline_sass request" in str(exc.value) and "conservative" in str(exc.value)
    assert sp.parse("exact_safe", allowed=("nvidia_mimicry",)).spelling == "nvidia_mimicry"


@pytest.mark.parametrize("spelling", ["hardware", "nvidia_mimicry+rows", "unsafe_measured"])
def test_a_global_default_never_names_a_lowering(spelling):
    with pytest.raises(sp.SchedSpellingError, match="only a block's sched"):
        sp.check_global(sp.parse(spelling))
    with pytest.raises(sp.SchedSpellingError):
        sp.resolve([("edit", None), ("global", spelling)])
    with pytest.raises(sp.SchedSpellingError, match=sp.ENV):
        sp.global_default({sp.ENV: spelling})


def test_the_env_default_reads_a_preset_or_nothing_and_never_falls_back():
    assert sp.global_default({}) is None
    assert sp.global_default({sp.ENV: "  "}) is None
    assert sp.global_default({sp.ENV: "exact_safe"}).spelling == "nvidia_mimicry"
    with pytest.raises(sp.SchedSpellingError, match=sp.ENV):
        sp.global_default({sp.ENV: "consrvative"})


def test_the_most_specific_level_that_is_set_wins():
    levels = [("edit", None), ("block", ""), ("request", "exact"), ("global", "conservative")]
    sched, source = sp.resolve(levels)
    assert (sched.spelling, source) == ("exact", "request")
    assert sp.resolve([("edit", "hardware"), ("global", "conservative")])[0].spelling == "hardware"
    assert [x if isinstance(x, str) else x.spelling for x in sp.resolve([])] == ["nvidia_mimicry", "default"]


def test_a_request_never_names_a_lowering_and_a_block_may():
    # a request's mode reaches every block of an apply, as a global default reaches every build
    with pytest.raises(sp.SchedSpellingError, match="a request setting"):
        sp.resolve([("block", None), ("request", "hardware")])
    assert sp.resolve([("block", "hardware"), ("request", "conservative")])[0].spelling == "hardware"


def test_what_a_caller_allows_binds_the_default_too():
    with pytest.raises(sp.SchedSpellingError, match="built-in default"):
        sp.resolve([], allowed=("conservative",))


def test_an_old_name_and_its_new_one_are_the_same_setting():
    assert sp.parse("exact_safe") == sp.parse("nvidia_mimicry") == sp.parse("nvidia_safe")
    assert len({sp.parse("unsafe_measured"), sp.parse("nvidia_mimicry+rows")}) == 1


def test_a_bad_specific_setting_refuses_instead_of_falling_through():
    with pytest.raises(sp.SchedSpellingError, match="for block"):
        sp.resolve([("block", "nvidia_mimicy"), ("global", "conservative")])


def test_a_report_says_what_ran_and_where_it_came_from():
    assert sp.parse("conservative").report("global", via=sp.ENV) == {
        "preset": "conservative", "source": "global", "via": sp.ENV}
    assert sp.parse("hardware").report("block") == {
        "preset": "hardware", "source": "block", "label": "below_contract"}


def test_the_research_knobs_are_named_and_labelled():
    assert {"CONS_RISKY", "CONS_LEAN", "CONS_ULTRA", "CONS_NO_PLUS1", "CONS_NO_PF", "CONS_NO_REPAIR",
            "CONS_SETWAIT", "CONS_EXACT_BASE", "CONS_NOCAP", "SAFEFIX", "EXACT_FLOORS",
            "FP64LAWS", "V3LAWS", "V3PLACE", "SASS_SCHED_CEILING", "SASS_WAR_ELISION_CANDIDATES",
            "SASS_RW_ALLOW_GUESS", "FLOORS_CALIB"} == set(sp.RESEARCH_KNOBS)
    assert all("research only" in why for why in sp.RESEARCH_KNOBS.values())


def test_research_knobs_reads_the_environment_as_sass_sched_does():
    # any value but the empty string turns a knob on, "0" included, as sass_sched's bool() reads it
    assert sp.research_knobs({}) == ()
    assert sp.research_knobs({"CONS_NO_REPAIR": "1", "CONS_RISKY": "0", "CONS_ULTRA": ""}) == (
        "CONS_RISKY", "CONS_NO_REPAIR")
    # CONS_SETWAIT is research at 0 only: 2 spells its default, and any other value refuses the build
    assert sp.research_knobs({"CONS_SETWAIT": "0"}) == ("CONS_SETWAIT",)
    assert sp.research_knobs({"CONS_SETWAIT": "2"}) == ()
    # SAFEFIX and EXACT_FLOORS are research at 0 only, the one value predict_stall reads as off
    assert sp.research_knobs({"SAFEFIX": "0", "EXACT_FLOORS": "0"}) == ("SAFEFIX", "EXACT_FLOORS")
    assert sp.research_knobs({"SAFEFIX": "1", "EXACT_FLOORS": ""}) == ()
    assert sp.research_knobs({"KG_SCHED_DEFAULT": "conservative", "LIFT_DOM": "0.5"}) == ()
    assert [sp.research_setting(k) for k in ("CONS_SETWAIT", "CONS_NOCAP")] == ["CONS_SETWAIT=0",
                                                                                 "CONS_NOCAP"]


@pytest.mark.parametrize("key, subset", [("FP64LAWS", "raw, iss"), ("V3LAWS", "s2urbar"),
                                          ("V3PLACE", "0")])
def test_a_partial_or_disabled_law_group_is_a_research_option(key, subset):
    for value in ("0", "", subset):
        assert sp.research_knobs({key: value}) == (key,)
    for value in ("1", "all", ", ".join(sorted(sp.LAW_GROUPS[key], reverse=True))):
        assert sp.research_knobs({key: value}) == ()


def test_weaker_scheduler_settings_are_identified_using_the_engine_value_rules():
    assert sp.research_knobs({"SASS_SCHED_CEILING": " LIKELY ", "SASS_WAR_ELISION_CANDIDATES": "yes",
                              "SASS_RW_ALLOW_GUESS": "1", "FLOORS_CALIB": "overlay.pkl"}) == (
        "SASS_SCHED_CEILING", "SASS_WAR_ELISION_CANDIDATES", "SASS_RW_ALLOW_GUESS", "FLOORS_CALIB")
    for ceiling in ("off", "safe", ""):
        assert sp.research_knobs({"SASS_SCHED_CEILING": ceiling, "SASS_WAR_ELISION_CANDIDATES": "0",
                                  "SASS_RW_ALLOW_GUESS": "yes", "FLOORS_CALIB": ""}) == ()
    assert sp.research_setting("SASS_SCHED_CEILING") == "SASS_SCHED_CEILING=likely"
    assert sp.research_setting("SASS_RW_ALLOW_GUESS") == "SASS_RW_ALLOW_GUESS=1"


def test_a_global_lowering_is_refused_as_a_lowering_whatever_the_caller_runs():
    with pytest.raises(sp.SchedSpellingError, match="below NVIDIA's own spacing"):
        sp.global_default({sp.ENV: "hardware"}, allowed=("nvidia_mimicry", "conservative"))
    with pytest.raises(sp.SchedSpellingError, match="not offered here"):
        sp.global_default({sp.ENV: "nvidia_mimicry_nocap"}, allowed=("nvidia_mimicry", "conservative"))
