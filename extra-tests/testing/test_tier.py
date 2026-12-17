"""The tier runner end to end on a small repository of two units: legs per unit and tier, the timing leg, a red
leg's failures rerun alone, a hung leg killed, the memory charges, and run.json."""
import json
import os
import textwrap
from pathlib import Path

import pytest

import flake_ledger
import membudget
import tier
import units as units_toml

UNITS_TOML = """
[[unit]]
path = "u"
name = "u"
kind = "product"
tests = ["extra-tests/u"]
timing = {cpu = 1}
gb_per_worker = 1

[[unit]]
path = "v"
name = "v"
kind = "product"
tests = ["extra-tests/v"]
tiers = ["cpu", "corpus"]
gb_per_worker = 2

[[unit]]
path = "w"
name = "w"
kind = "maintainer"
tests = ["extra-tests/w"]
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    files = {
        "units.toml": UNITS_TOML,
        "tests/unit.py": "IMPORTS = ()\n",
        "u/__init__.py": "",
        "extra-tests/u/test_u.py": """
            import pytest
            def test_ok(): pass
            @pytest.mark.timing
            def test_budget(): pass
            """,
        # red only under xdist: a failure under load, which passes alone
        "extra-tests/v/test_v1.py": "import os\ndef test_alone(): assert 'PYTEST_XDIST_WORKER' not in os.environ\n",
        "extra-tests/v/test_v2.py": "def test_steady(): assert 0, 'always'\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(textwrap.dedent(text))
    (root / "v").mkdir()
    (root / "w").mkdir()
    monkeypatch.setattr(tier, "ROOT", root)
    monkeypatch.setattr(units_toml, "ROOT", root)
    monkeypatch.setenv("KG_MEM_MAX_GB", "8")
    monkeypatch.setenv("KG_CPUS", "4")
    return root


def run_json(tmp_path) -> dict:
    record = json.loads((tmp_path / "logs" / "run.json").read_text())
    return {leg["name"]: leg for leg in record["legs"]}


def test_a_run_has_a_leg_per_unit_and_declared_tier_then_the_timing_leg(repo, tmp_path):
    assert tier.main(["run", "--tier", "cpu,corpus", "--no-cargo", "--jobs", "2"]) == 1
    legs = run_json(tmp_path)
    assert set(legs) == {"u cpu", "u cpu timing", "v cpu", "v corpus", "w cpu"}
    assert legs["u cpu"]["status"] == "pass" and "passed=1 " in legs["u cpu"]["counts"]
    assert legs["u cpu timing"]["status"] == "pass" and "passed=1 " in legs["u cpu timing"]["counts"]
    assert legs["w cpu"]["status"] == "skipped" and "no tests in extra-tests/w yet" in legs["w cpu"]["note"]
    # a declared tier that selects nothing passes and says so (its tests may not exist yet)
    assert legs["v corpus"]["status"] == "pass" and "no test in the corpus tier" in legs["v corpus"]["note"]


def test_a_tier_the_unit_says_must_select_tests_is_red_when_it_selects_none(repo, tmp_path):
    toml = repo / "units.toml"
    toml.write_text(toml.read_text().replace('tiers = ["cpu", "corpus"]', 'tiers = ["cpu", "corpus"]\nmust_select = ["corpus"]'))
    assert tier.main(["run", "--tier", "corpus", "--units", "v", "--no-cargo", "--jobs", "1"]) == 1
    leg = run_json(tmp_path)["v corpus"]
    assert leg["status"] == "red" and "must_select" in leg["note"]


def test_a_red_legs_failures_rerun_alone_and_the_lone_passes_reach_the_ledger(repo, tmp_path):
    pytest.importorskip("xdist", reason="a failure under load needs pytest-xdist's workers")
    assert tier.main(["run", "--tier", "cpu", "--units", "v", "--no-cargo", "--jobs", "2"]) == 1
    leg = run_json(tmp_path)["v cpu"]
    assert leg["workers"] == 2 and leg["status"] == "red"
    assert leg["failed"] == ["extra-tests/v/test_v1.py::test_alone", "extra-tests/v/test_v2.py::test_steady"]
    assert leg["passed_alone"] == ["extra-tests/v/test_v1.py::test_alone"]
    assert [r["test"] for r in flake_ledger.read_rows()] == ["extra-tests/v/test_v1.py::test_alone"]
    assert flake_ledger.report(30, 5)[0][1:] == ("extra-tests/v/test_v1.py::test_alone", "v")


def test_a_hung_leg_is_killed_and_names_the_test_still_running(repo, tmp_path, monkeypatch):
    (repo / "extra-tests/w/test_hang.py").parent.mkdir(parents=True)
    (repo / "extra-tests/w/test_hang.py").write_text("import time\ndef test_hang(): time.sleep(600)\n")
    monkeypatch.setattr(tier, "LEG_DEADLINE_S", 8)
    assert tier.main(["run", "--tier", "cpu", "--units", "w", "--no-cargo", "--no-rerun"]) == 1
    leg = run_json(tmp_path)["w cpu"]
    assert leg["status"] == "hung" and "extra-tests/w/test_hang.py::test_hang" in leg["note"]


def test_the_regular_tier_samples_the_slow_tests_by_slot(repo, tmp_path, monkeypatch):
    durations = tmp_path / "cache" / "rsi-tier" / "durations"
    durations.mkdir(parents=True)
    (durations / "u.json").write_text(json.dumps({"tests": {"extra-tests/u/test_u.py::test_ok": 5.0}}))
    monkeypatch.setenv("SLOT", "3")
    tier.main(["run", "--tier", "cpu", "--units", "u", "--no-cargo", "--regular"])
    record = json.loads((tmp_path / "logs" / "run.json").read_text())
    assert record["sample"] == "3/16"
    log = (tmp_path / "logs" / "u_cpu.log").read_text()
    assert "--rotate 3/16" in log.splitlines()[0]


def test_a_unit_name_that_does_not_exist_is_refused(repo):
    with pytest.raises(SystemExit, match="no unit named nope"):
        tier.main(["run", "--units", "nope", "--list"])


def test_workers_follow_memory_cores_and_files(repo, monkeypatch):
    monkeypatch.setattr(tier, "pytest_available", lambda plugin: True)    # the plan, whatever this environment holds
    every = units_toml.load()
    legs = tier.plan(every, ("cpu",), [], cargo=False, cores=16, jobs=None, budget=3.0)
    by = {leg.name: leg for leg in legs}
    assert by["u cpu"].workers == 1                      # one test file
    assert by["v cpu"].workers == 1                      # 3 GB fits one worker of 2 GB
    assert by["v cpu"].charge_gb == 2.0
    legs = tier.plan(every, ("cpu",), [], cargo=False, cores=16, jobs=None, budget=40.0)
    assert {leg.name: leg.workers for leg in legs}["v cpu"] == 2   # two files


def test_memory_helpers():
    assert membudget.leg_charge_gb(2, 1.5, 5) == 5 and membudget.leg_charge_gb(4, 1.5, 5) == 6
    assert membudget.workers_that_fit(10, 4, 8) == 2 and membudget.workers_that_fit(1, 4, 8) == 1
    assert membudget.available_gb() > 0 and membudget.total_gb() > 0
    assert os.getpgrp() in membudget.group_rss_gb()


def test_the_xdist_options_leave_a_rerun_alone():
    argv = ["python", "-m", "pytest", "-n", "4", "--dist", "loadgroup", "-p", "xdist", "-q"]
    assert tier._without_xdist(argv) == ["python", "-m", "pytest", "-q"]


def test_paths_after_the_double_dash_run_just_those_tests_in_their_units_legs(repo, tmp_path):
    assert tier.main(["run", "--no-cargo", "--", "-q", "extra-tests/v/test_v2.py::test_steady",
                      "-k", "steady"]) == 1
    legs = run_json(tmp_path)
    assert set(legs) == {"v cpu"} and legs["v cpu"]["failed"] == ["extra-tests/v/test_v2.py::test_steady"]
    with pytest.raises(SystemExit, match="in no unit's test folders"):
        tier.main(["run", "--list", "--", str(repo / "extra-tests")])


def test_a_selection_the_caller_narrowed_to_no_test_is_red(repo, tmp_path):
    """A mistyped -k made pytest exit 5, which every leg not in must_select turned into a pass,
    so the run said `1 of 1 legs green`."""
    assert tier.main(["run", "--no-cargo", "--units", "u", "--jobs", "1", "--", "-k", "no_such_test"]) == 1
    leg = run_json(tmp_path)["u cpu"]
    assert leg["status"] == "red" and leg["rc"] == 5 and "selected no test" in leg["note"]
    assert tier.main(["run", "--tier", "corpus", "--no-cargo", "--", "extra-tests/v/test_v2.py"]) == 1
    assert run_json(tmp_path)["v corpus"]["status"] == "red"


def test_a_narrowed_selection_passes_when_one_leg_runs_its_tests(repo, tmp_path):
    """A -k meant for one tier need not match another: the corpus leg that selects nothing stays a pass."""
    assert tier.main(["run", "--tier", "cpu,corpus", "--units", "u,v", "--no-cargo", "--jobs", "1", "--",
                      "-k", "test_ok"]) == 0
    legs = run_json(tmp_path)
    assert legs["u cpu"]["status"] == "pass" and legs["v corpus"]["status"] == "pass"


def test_a_selection_of_a_timing_test_alone_passes(repo, tmp_path):
    """The empty check counted only the concurrent legs, so a -k that matched only a
    timing test ran and passed it and the run still exited 1."""
    assert tier.main(["run", "--no-cargo", "--units", "u", "--jobs", "1", "--", "-k", "test_budget"]) == 0
    assert run_json(tmp_path)["u cpu timing"]["status"] == "pass"


def test_an_attached_k_option_and_a_path_with_no_leg_in_the_tier_are_the_callers_selection(repo, tmp_path):
    """-kEXPR was not seen as a selection, and a named test of a CPU-only unit with
    --tier corpus planned no leg at all, so both ran nothing and exited 0."""
    assert tier.main(["run", "--no-cargo", "--units", "u", "--jobs", "1", "--", "-knosuchthing"]) == 1
    assert tier.main(["run", "--tier", "corpus", "--no-cargo", "--", "extra-tests/u/test_u.py::test_ok"]) == 1
    assert tier.caller_selects(["-mslow"], []) and not tier.caller_selects(["--maxfail", "1", "-q"], [])


def test_an_empty_selection_in_a_sampled_run_says_the_sample_may_have_left_its_tests_out(repo, tmp_path):
    """--rotate and the opt-in filter drop tests before pytest reads -k, so a -k matching only
    sampled-out tests read red with words that blamed the selection alone."""
    leg = tier.Leg("u cpu", None, "cpu", "pytest", [], tmp_path, rc=5, status="pass")
    assert tier.refuse_empty_selection([leg], sampled=True)
    assert leg.status == "red" and "--rotate" in leg.note and "WHOLE=1" in leg.note and "optin_env" in leg.note
