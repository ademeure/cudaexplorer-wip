"""Controls for testing/rsi_pytest.py (TEST plan P1).

Each control runs a small forged suite through the plugin with pytester. The
last test proves the controls can fail: for every line tagged
``# guard: <name>`` in the plugin it writes a copy with that line replaced by
``pass``, runs the controls in ``GUARDS[name]`` against the copy, and requires
every one of them to go red.

Run: ``python -m pytest testing/test_rsi_pytest.py``. ``RSI_PYTEST_PLUGIN``
points the controls at another copy of the plugin (the mutation test uses it).
"""
from __future__ import annotations

import importlib.util
import json
import ctypes.util
import os
import re
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLUGIN_PATH = Path(os.environ.get("RSI_PYTEST_PLUGIN", ROOT / "testing" / "rsi_pytest.py"))

# guard tag in rsi_pytest.py -> the controls that must go red without that line
GUARDS = {
    "markers": ["test_tier_markers_are_registered"],
    "unmarked-cpu": ["test_unmarked_test_is_cpu"],
    "fixture-tier": ["test_resource_fixture_implies_its_tier"],
    "tier-select": ["test_tier_runs_only_its_own_tests"],
    "tier-rank": ["test_several_tier_marks_run_in_the_most_demanding"],
    "tier-skip": ["test_skip_fails_under_tier", "test_imperative_xfail_fails_under_tier"],
    "xfail-shape": ["test_loose_xfail_fails_under_tier"],
    "xfail-run": ["test_xfail_that_never_runs_fails_under_tier"],
    "xfail-known-id": ["test_xfail_id_must_be_a_known_issues_entry"],
    "skipped-collector": ["test_module_level_skip_fails", "test_conftest_skip_fails"],
    "empty-module": ["test_module_without_tests_fails"],
    "vacuous-every-tier": ["test_vacuous_module_fails_in_every_tier"],
    "nonempty": ["test_nonempty_refuses_empty"],
    "summary": ["test_summary_line_names_unit_tier_counts"],
    "emptied-by": ["test_a_run_the_filters_empty_says_which_filters",
                   "test_a_run_the_filters_empty_under_xdist_says_so_too"],
    "timing-count": ["test_timing_count_must_match_the_timing_tests"],
    "timing-count-xdist": ["test_a_worker_hands_a_wrong_timing_count_to_the_controller"],
    "undeclared-tier": ["test_a_tier_the_unit_does_not_declare_fails_the_run"],
    "undeclared-tier-exit": ["test_a_tier_the_unit_does_not_declare_fails_the_run"],
    "undeclared-tier-xdist": ["test_a_worker_hands_an_undeclared_tier_to_the_controller"],
    "fast-deselect": ["test_fast_deselects_the_recorded_slow_tests"],
    "slow-select": ["test_slow_runs_only_the_recorded_slow_tests"],
    "rotate-deselect": ["test_rotate_runs_a_recorded_slow_test_in_one_slot_of_n"],
    "part-deselect": ["test_the_parts_of_a_leg_run_each_test_once_by_file"],
    "only-test-deselect": ["test_only_test_runs_the_named_test_of_its_file_or_the_whole_file_when_none_matches"],
    "rotate-keeps-tree-scan": ["test_rotate_never_leaves_out_a_tree_scan"],
    "vouched-deselect": ["test_vouched_leaves_out_only_the_tree_scans_of_files_that_name_the_mark"],
    "optin-deselect": ["test_an_optin_test_is_not_selected_until_its_env_is_set"],
    "optin-vacuous": ["test_an_empty_optin_module_still_fails"],
    "timing-record-error": ["test_a_deferring_leg_records_nothing_it_cannot_vouch_for"],
    "timing-record-miscount": ["test_a_deferring_leg_under_xdist_records_its_timing_leg_once"],
    "timing-record-refused": ["test_a_deferring_leg_records_nothing_it_cannot_vouch_for"],
    "load-stamp": ["test_summary_line_names_unit_tier_counts"],
    "rerun-alone": ["test_a_red_run_says_its_load_and_how_to_rerun_alone"],
    "timing-auto": ["test_timing_auto_leaves_them_out_of_a_parallel_run_and_fails_it"],
    "timing-follow-up": ["test_timing_auto_leaves_them_out_of_a_parallel_run_and_fails_it"],
    "timing-auto-exit": ["test_timing_auto_leaves_them_out_of_a_parallel_run_and_fails_it"],
    "longest-first": ["test_loadgroup_hands_out_the_longest_recorded_unit_first"],
    "crash-requeue": ["test_a_dead_worker_leaves_no_test_unrun_and_no_hang"],
    "worker-down": ["test_a_worker_that_dies_after_its_tests_fails_the_run_and_says_so",
                    "test_a_worker_that_dies_in_a_run_the_filters_emptied_fails_it_too"],
    "park-serves": ["test_a_file_boundary_parks_all_but_the_most_recent_sass_serves"],
    "durations-loaded": ["test_a_loaded_run_only_adds_and_lowers_recorded_seconds"],
    "durations-tier": ["test_record_durations_records_the_tier_that_owns_each_test"],
    "durations-reused": ["test_a_test_whose_pass_the_gate_cache_reused_records_no_seconds"],
    "durations-no-unit": ["test_a_run_outside_a_checkout_records_nothing_unless_told_where"],
    "busy-setup-retry": ["test_a_shared_fixture_a_busy_box_failed_is_built_again_for_the_next_test"],
    "terminal-signals": ["test_every_test_starts_with_sigint_and_sighup_as_a_terminal_leaves_them"],
    "dir-collected-once": ["test_a_directory_is_collected_once_however_many_of_its_files_are_named"],
    "keep-duplicates-afresh": ["test_a_file_named_twice_runs_as_pytest_runs_it"],
}


def _load_plugin():
    spec = importlib.util.spec_from_file_location("rsi_pytest_under_test", PLUGIN_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PLUGIN = _load_plugin()


def run(pytester, *args):
    return pytester.runpytest("-p", "no:cacheprovider", *args, plugins=[PLUGIN])


def test_tier_markers_are_registered(pytester):
    pytester.makepyfile("import pytest\n@pytest.mark.gpu\ndef test_a(): pass\n")
    run(pytester, "--strict-markers").assert_outcomes(passed=1)


def test_unmarked_test_is_cpu(pytester):
    pytester.makepyfile("def test_a(): pass\n")
    run(pytester, "--tier", "cpu").assert_outcomes(passed=1)
    run(pytester, "--tier", "gpu").assert_outcomes(deselected=1)
    run(pytester, "-m", "cpu").assert_outcomes(passed=1)


def test_resource_fixture_implies_its_tier(pytester):
    pytester.makeconftest("import pytest\n@pytest.fixture\ndef kbox_boundary(): return 1\n")
    pytester.makepyfile("def test_a(kbox_boundary): pass\n")
    run(pytester, "--tier", "gpu").assert_outcomes(passed=1)
    run(pytester, "--tier", "cpu").assert_outcomes(deselected=1)


def test_tier_runs_only_its_own_tests(pytester):
    pytester.makepyfile("import pytest\n@pytest.mark.gpu\ndef test_gpu(): assert 0\ndef test_cpu(): pass\n")
    run(pytester, "--tier", "cpu").assert_outcomes(passed=1, deselected=1)


def test_several_tier_marks_run_in_the_most_demanding(pytester):
    pytester.makepyfile("import pytest\n@pytest.mark.corpus\n@pytest.mark.gpu\ndef test_a(): pass\n")
    run(pytester, "--tier", "gpu").assert_outcomes(passed=1)
    run(pytester, "--tier", "corpus").assert_outcomes(deselected=1)


SKIPS = """
import pytest
@pytest.fixture
def needs_corpus(): pytest.skip("no corpus in fixture")
def test_call(): pytest.skip("no nvcc on PATH")
@pytest.mark.skipif(True, reason="skipif said so")
def test_mark(): pass
def test_fixture(needs_corpus): pass
"""


def test_skip_fails_under_tier(pytester):
    pytester.makepyfile(SKIPS)
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(failed=1, errors=2)  # a skip in setup fails as an error
    for why in ("no corpus in fixture", "no nvcc on PATH", "skipif said so"):
        r.stdout.fnmatch_lines([f"*a skip is a failure in a tier run*{why}*"])


def test_skip_stays_a_skip_without_tier(pytester):
    pytester.makepyfile(SKIPS)
    run(pytester).assert_outcomes(skipped=3)


def test_imperative_xfail_fails_under_tier(pytester):
    pytester.makepyfile("import pytest\ndef test_a(): pytest.xfail('E1-2 later')\n")
    run(pytester, "--tier", "cpu").assert_outcomes(failed=1)


def test_loose_xfail_fails_under_tier(pytester):
    pytester.makepyfile(
        "import pytest\n"
        "@pytest.mark.xfail(reason='E3-05 known')\ndef test_loose(): assert 0\n"
        "@pytest.mark.xfail(strict=True, reason='flaky, see chat')\ndef test_no_id(): assert 0\n")
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(errors=2)
    r.stdout.fnmatch_lines(["*xfail without strict=True*", "*does not start with a bug id*"])


def test_xfail_that_never_runs_fails_under_tier(pytester):
    pytester.makepyfile("import pytest\n@pytest.mark.xfail(strict=True, run=False, reason='E3-05: hangs')\n"
                        "def test_a(): assert 0\n")
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(errors=1)
    r.stdout.fnmatch_lines(["*xfail(run=False) never runs the test*"])


def test_xfail_id_must_be_a_known_issues_entry(pytester):
    # inside a repo with docs/KNOWN_ISSUES.md, a carry names one of its
    # entries (a heading or a table row), not any id-shaped word
    pytester.mkdir("docs")
    (pytester.path / "docs" / "KNOWN_ISSUES.md").write_text(
        "# Known issues\n\n### KI-3 a heading entry\n\n| id | gate |\n|---|---|\n| KI-4e | a row |\n"
        "KI-9 is only mentioned in prose\n")
    pytester.makepyfile(
        "import pytest\n"
        "@pytest.mark.xfail(strict=True, reason='KI-3: heading')\ndef test_heading(): assert 0\n"
        "@pytest.mark.xfail(strict=True, reason='KI-4e: row')\ndef test_row(): assert 0\n"
        "@pytest.mark.xfail(strict=True, reason='KI-9: prose only')\ndef test_prose(): assert 0\n"
        "@pytest.mark.xfail(strict=True, reason='OPDUMP-P1 no entry')\ndef test_other(): assert 0\n")
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(xfailed=2, errors=2)
    r.stdout.fnmatch_lines(["*xfail id 'KI-9' is not an entry of docs/KNOWN_ISSUES.md*"])
    r.stdout.fnmatch_lines(["*xfail id 'OPDUMP-P1' is not an entry*"])


def test_xfail_may_cite_an_issue_number_an_entry_or_a_mapping_row_defines(pytester):
    # a new entry is headed by its GitHub issue number; an older KI id's row maps it to one
    pytester.mkdir("docs")
    (pytester.path / "docs" / "KNOWN_ISSUES.md").write_text(
        "# Known issues\n\n### #77 a new entry\n\n### KI-5 an older one\n\n"
        "| Id | Issue |\n|---|---|\n| KI-5 | #88 |\n\nsee #99 in prose\n")
    pytester.makepyfile(
        "import pytest\n"
        "@pytest.mark.xfail(strict=True, reason='#77: heading')\ndef test_new(): assert 0\n"
        "@pytest.mark.xfail(strict=True, reason='#88: mapped')\ndef test_mapped(): assert 0\n"
        "@pytest.mark.xfail(strict=True, reason='KI-5: old id')\ndef test_old(): assert 0\n"
        "@pytest.mark.xfail(strict=True, reason='#99: prose only')\ndef test_prose(): assert 0\n")
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(xfailed=3, errors=1)
    r.stdout.fnmatch_lines(["*xfail id '#99' is not an entry of docs/KNOWN_ISSUES.md*"])


def test_a_mapping_row_without_its_entry_defines_neither_id(pytester):
    # deleting an entry retires its KI id and its issue number, even if its row stays behind
    pytester.mkdir("docs")
    (pytester.path / "docs" / "KNOWN_ISSUES.md").write_text(
        "# Known issues\n\n| Id | Issue |\n|---|---|\n| KI-8 | #17 |\n")
    pytester.makepyfile(
        "import pytest\n"
        "@pytest.mark.xfail(strict=True, reason='KI-8: gone')\ndef test_old(): assert 0\n"
        "@pytest.mark.xfail(strict=True, reason='#17: gone')\ndef test_new(): assert 0\n")
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(errors=2)


def test_strict_xfail_with_bug_id_is_the_carry(pytester):
    pytester.makepyfile("import pytest\n@pytest.mark.xfail(strict=True, reason='T1-104: order-dependent')\n"
                        "def test_a(): assert 0\n")
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(xfailed=1)
    assert r.ret == 0


def test_module_level_skip_fails(pytester):
    pytester.makepyfile("import pytest\npytest.skip('no widget', allow_module_level=True)\ndef test_a(): pass\n")
    r = run(pytester)
    r.assert_outcomes(failed=1)
    r.stdout.fnmatch_lines(["*skipped whole*no widget*"])


def test_conftest_skip_fails(pytester):
    sub = pytester.mkpydir("sub")
    (sub / "conftest.py").write_text("import pytest\npytest.skip('no bundle', allow_module_level=True)\n")
    (sub / "test_x.py").write_text("def test_a(): pass\n")
    r = run(pytester)
    r.assert_outcomes(failed=1)
    r.stdout.fnmatch_lines(["*skipped whole*no bundle*"])


def test_module_without_tests_fails(pytester):
    pytester.makepyfile(test_helpers="def helper(): return 1\n")
    r = run(pytester)
    r.assert_outcomes(failed=1)
    r.stdout.fnmatch_lines(["*collected 0 tests*"])


def test_vacuous_module_fails_in_every_tier(pytester):
    pytester.makepyfile("import pytest\npytest.importorskip('no_such_module_rsi')\ndef test_a(): pass\n")
    for tier in PLUGIN.TIERS:
        run(pytester, "--tier", tier).assert_outcomes(failed=1)


def test_nonempty_refuses_empty():
    with pytest.raises(pytest.fail.Exception, match="rows: empty"):
        PLUGIN.nonempty([], "rows")
    with pytest.raises(pytest.fail.Exception):
        PLUGIN.nonempty(iter(()), "rows")
    assert PLUGIN.nonempty(iter([1]), "rows") == [1]


def _offering_counter(pytester) -> Path:
    """A test directory and a test package of six files each, and a conftest that writes down, once collection
    ends, every file pytest offered to pytest_collect_file, once per offer; returns where it writes them."""
    pytester.makeconftest(
        "from pathlib import Path\n"
        "OFFERED = []\n"
        "def pytest_collect_file(file_path, parent):\n"
        "    OFFERED.append(file_path.relative_to(Path(__file__).parent).as_posix())\n"
        "def pytest_collection_finish(session):\n"
        "    Path(__file__).with_name('offered.txt').write_text('\\n'.join(OFFERED))\n")
    for d in ("tests", "pkg"):
        (pytester.path / d).mkdir()
        for i in range(6):
            (pytester.path / d / f"test_{i}.py").write_text(f"def test_{d}_{i}(): pass\n")
    (pytester.path / "pkg" / "__init__.py").write_text("")
    return pytester.path / "offered.txt"


def _collected_ids(result) -> list:
    return [line for line in result.stdout.lines if "::" in line]


def test_a_directory_is_collected_once_however_many_of_its_files_are_named(pytester):
    # pytest collects a named file's directory again for each file named (Session.collect's handle_dupes=False),
    # so four named files of a directory of six would offer each of its files four times
    offered = _offering_counter(pytester)
    named = [f"{d}/test_{i}.py" for d in ("tests", "pkg") for i in (0, 2, 3, 5)]
    r = run(pytester, "--collect-only", "-q", *named)
    assert r.ret == 0, r.stdout.str()
    seen = offered.read_text().split("\n")
    assert {f"{d}/test_{i}.py" for d in ("tests", "pkg") for i in range(6)} <= set(seen), seen
    assert not {f for f in seen if seen.count(f) > 1}, f"offered more than once: {sorted(seen)}"
    # the same tests, in the same order, as pytest alone collects
    assert _collected_ids(r) == [f"{f}::test_{f.split('/')[0]}_{f[-4]}" for f in named], r.stdout.str()
    plain = pytester.runpytest("-p", "no:cacheprovider", "--collect-only", "-q", *named)
    assert _collected_ids(plain) == _collected_ids(r), plain.stdout.str()


def test_a_file_named_twice_runs_as_pytest_runs_it(pytester):
    # pytest drops a repeated argument, but under --keep-duplicates each naming of a file gets its own module node,
    # so a module-scoped fixture is set up and torn down once per naming; a kept directory report would hand the
    # same node out again and set the fixture up twice before its teardown
    _offering_counter(pytester)
    (pytester.path / "tests" / "test_1.py").write_text(
        "import pytest\n"
        "HELD = []\n"
        "@pytest.fixture(scope='module')\n"
        "def held():\n"
        "    assert not HELD, 'set up again before its teardown'\n"
        "    HELD.append(1)\n"
        "    yield\n"
        "    HELD.pop()\n"
        "def test_tests_1(held): pass\n")
    args = ["tests/test_1.py", "tests/test_1.py", "pkg/test_4.py", "tests/test_1.py"]
    for flags, passed in (((), 2), (("--keep-duplicates",), 4)):
        pytester.runpytest("-p", "no:cacheprovider", *flags, *args).assert_outcomes(passed=passed)
        run(pytester, *flags, *args).assert_outcomes(passed=passed)
        ids = [run(pytester, "--collect-only", "-q", *flags, *args), pytester.runpytest(
            "-p", "no:cacheprovider", "--collect-only", "-q", *flags, *args)]
        assert _collected_ids(ids[0]) == _collected_ids(ids[1]), (flags, ids[0].stdout.str(), ids[1].stdout.str())


def test_two_arches_keeps_sm_100a_and_one_other_that_varies_by_test():
    from rsi_core.arches import ALL_ARCHS
    fleet = list(ALL_ARCHS)         # the fleet's one definition (sass-isa/tests/test_arch_fleet_is_not_restated.py)
    picks = {f"test_{i}": PLUGIN.two_arches(fleet, f"test_{i}") for i in range(64)}
    for key, got in picks.items():
        assert len(got) == 2 and "sm_100a" in got and got == sorted(got, key=fleet.index), got
        assert PLUGIN.two_arches(fleet, key) == got == PLUGIN.two_arches(iter(fleet), key)
    assert {a for got in picks.values() for a in got} == set(fleet)
    with pytest.raises(ValueError, match="needs sm_100a"):
        PLUGIN.two_arches(["sm_90a", "sm_120a"], "test_x")


def test_summary_line_names_unit_tier_counts(pytester):
    pytester.makepyfile("import pytest\n@pytest.mark.gpu\ndef test_g(): pass\ndef test_c(): pass\n")
    r = run(pytester, "--tier", "cpu")
    r.stdout.re_match_lines([rf"\[rsi\] unit={re.escape(pytester.path.name)} tier=cpu passed=1 failed=0 "
                             r"error=0 skipped=0 xfailed=0 xpassed=0 deselected=1 seconds=\d+\.\d "
                             r"load=(\d+\.\d|\?)->(\d+\.\d|\?)/\d+$"])


def test_a_run_the_filters_empty_says_which_filters(pytester, monkeypatch):
    """Exit 5 after the plugin's own filters left nothing: one line names
    each filter and its count (testing/tier.py reads it for make quick's
    subset legs). Nothing else that ends with no test says it."""
    gpu = pytester.makepyfile(test_gpu="import pytest\n@pytest.mark.gpu\ndef test_g(): pass\n"
                                       "@pytest.mark.gpu\ndef test_h(): pass\n")
    r = run(pytester, "--tier", "cpu", gpu)
    assert r.ret == pytest.ExitCode.NO_TESTS_COLLECTED, r.ret
    r.stdout.fnmatch_lines(["[[]rsi nothing selected[]] after the tier filter: 2 collected, "
                            "--tier cpu deselected 2"])
    mix = pytester.makepyfile(test_mix="import pytest\n@pytest.mark.gpu\ndef test_g(): pass\n"
                                       "@pytest.mark.timing\ndef test_t(): pass\n")
    r = run(pytester, "--tier", "cpu", "--timing", "defer", mix)
    r.stdout.fnmatch_lines(["[[]rsi nothing selected[]] after the tier and timing filters: 2 collected, "
                            "--tier cpu deselected 1, --timing defer deselected 1"])
    slow = pytester.makepyfile(test_slow="def test_s(): pass\n")
    _durations(pytester, monkeypatch, {"test_slow.py::test_s": 9.0})
    r = run(pytester, "--tier", "cpu", "--fast=2", slow)
    r.stdout.fnmatch_lines(["[[]rsi nothing selected[]] after the --fast filter: 1 collected, "
                            "--fast=2 deselected 1"])
    # a test ran; -k matched nothing (not the plugin's filter); nothing was collected
    for args in (["--tier", "gpu", gpu], ["--tier", "gpu", "-k", "nomatch", gpu]):
        r = run(pytester, *args)
        assert "nothing selected" not in r.stdout.str(), (args, r.stdout.str())
    (pytester.path / "empty").mkdir()
    r = run(pytester, "--tier", "cpu", pytester.path / "empty")
    assert r.ret == pytest.ExitCode.NO_TESTS_COLLECTED and "nothing selected" not in r.stdout.str()


def test_a_run_the_filters_empty_under_xdist_says_so_too(pytester, monkeypatch):
    """Under xdist the workers deselect; the controller says it all the same."""
    pytest.importorskip("xdist")
    pytester.makepyfile(test_gpu="import pytest\npytestmark = pytest.mark.gpu\n"
                        + "".join(f"def test_g{i}(): pass\n" for i in range(4)))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PLUGIN_PATH.parent), os.environ.get("PYTHONPATH", "")]))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2",
                                      "--tier", "cpu")
    assert r.ret == pytest.ExitCode.NO_TESTS_COLLECTED, r.ret
    r.stdout.fnmatch_lines(["[[]rsi nothing selected[]] after the tier filter: 4 collected, "
                            "--tier cpu deselected 4"])


def _shared_fixture_suite(pytester, failure):
    """A module-scoped fixture that raises ``failure`` on the attempts it names and logs each attempt to a file."""
    pytester.makepyfile(test_shared=f"""
import pathlib, pytest
LOG = pathlib.Path({str(pytester.path / "attempts")!r})
ATTEMPTS = []
@pytest.fixture(scope="module")
def box():
    ATTEMPTS.append(1)
    LOG.write_text(str(len(ATTEMPTS)))
    {failure}
    return 1
def test_a(box): pass
def test_b(box): pass
def test_c(box): pass
""")
    return pytester.path / "attempts"


def test_a_shared_fixture_a_busy_box_failed_is_built_again_for_the_next_test(pytester):
    """One setup that lost to the box costs one red, not a red for every test of its module."""
    log = _shared_fixture_suite(pytester, 'if len(ATTEMPTS) == 1: pytest.fail("Timeout (>900.0s) from pytest-timeout.")')
    run(pytester).assert_outcomes(errors=1, passed=2)
    assert log.read_text() == "2"


def test_a_shared_fixture_refused_a_slot_is_built_again_too(pytester):
    log = _shared_fixture_suite(pytester, 'if len(ATTEMPTS) == 1: raise RuntimeError("nvdisasm failed on x (exit None): '
                                          'no nvdisasm slot freed before the deadline (the box is busy)")')
    run(pytester).assert_outcomes(errors=1, passed=2)
    assert log.read_text() == "2"


def test_a_shared_fixture_that_keeps_timing_out_is_tried_twice_and_then_replays(pytester):
    log = _shared_fixture_suite(pytester, 'pytest.fail("Timeout (>900.0s) from pytest-timeout.")')
    run(pytester).assert_outcomes(errors=3)
    assert log.read_text() == "2"


def test_a_broken_shared_fixture_replays_without_another_attempt(pytester):
    log = _shared_fixture_suite(pytester, 'raise RuntimeError("the fixture is broken")')
    run(pytester).assert_outcomes(errors=3)
    assert log.read_text() == "1"


def test_a_real_pytest_timeout_in_a_shared_setup_costs_one_red(pytester, monkeypatch):
    """The real SIGALRM path: pytest-timeout's own Failed, raised inside the fixture, on a subprocess of its own."""
    pytest.importorskip("pytest_timeout")
    pytester.makepyfile(test_shared="""
import pytest, time
ATTEMPTS = []
@pytest.fixture(scope="module")
def box():
    ATTEMPTS.append(1)
    if len(ATTEMPTS) == 1:
        time.sleep(30)
    return 1
@pytest.mark.timeout(1)
def test_a(box): pass
def test_b(box): pass
""")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PLUGIN_PATH.parent), os.environ.get("PYTHONPATH", "")]))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider")
    r.assert_outcomes(errors=1, passed=1)


CENSUS_FILES = {"test_mix": "import pytest\ndef test_c(): pass\n@pytest.mark.corpus\ndef test_k(): pass\n"
                           "@pytest.mark.corpus\ndef test_k2(): pass\ndef test_g(kbox_boundary): pass\n",
                "test_plain": "def test_a(): pass\n"}


def _census(r) -> dict:
    lines = [ln for ln in r.stdout.lines if ln.startswith("[rsi tier census] ")]
    assert len(lines) == 1, r.stdout.str()
    return {os.path.basename(f): n for f, n in json.loads(lines[0].split(" ", 3)[3]).items()}


@pytest.mark.parametrize("xdist", [False, True], ids=["no-xdist", "xdist"])
def test_the_tier_census_counts_each_files_tests_by_tier_before_the_filters(pytester, monkeypatch, xdist):
    """make quick reads it to say what a cpu leg left out and to plan a named file's corpus and
    browser legs: per file, the tests of each tier (a resource fixture's tier included), counted
    before --tier deselects them, for the files that hold another tier's tests. Under xdist the
    workers collect, and the controller prints it."""
    pytester.makeconftest("import pytest\n@pytest.fixture\ndef kbox_boundary(): return 1\n")
    pytester.makepyfile(**CENSUS_FILES)
    if xdist:
        pytest.importorskip("xdist")
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PLUGIN_PATH.parent), os.environ.get("PYTHONPATH", "")]))
        r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2",
                                          "--tier", "cpu", "--tier-census")
    else:
        r = run(pytester, "--tier", "cpu", "--tier-census")
    r.assert_outcomes(passed=2)
    assert _census(r) == {"test_mix.py": {"cpu": 1, "corpus": 2, "gpu": 1}}, r.stdout.str()
    r = run(pytester, "--collect-only", "--tier-census")   # no --tier: every file
    assert _census(r) == {"test_mix.py": {"cpu": 1, "corpus": 2, "gpu": 1}, "test_plain.py": {"cpu": 1}}
    assert "[rsi tier census]" not in run(pytester, "--tier", "cpu").stdout.str()   # only when asked
    pytester.makepyfile(test_skips="import pytest\npytest.skip('no data', allow_module_level=True)\n")
    r = run(pytester, "--collect-only", "--tier", "cpu", "--tier-census")   # fails in every tier: counted
    assert _census(r)["test_skips.py"] == {"vacuous": 1}, r.stdout.str()


OPTIN = ("import os, pytest\n"
         "@pytest.mark.corpus\n@pytest.mark.optin_env('RSI_T_STATE_A', 'RSI_T_STATE_B')\n"
         "def test_live():\n"
         "    if not (os.environ.get('RSI_T_STATE_A') and os.environ.get('RSI_T_STATE_B')): pytest.skip('no state')\n"
         "@pytest.mark.corpus\ndef test_other(): pass\n")


def test_an_optin_test_is_not_selected_until_its_env_is_set(pytester, monkeypatch):
    """An opt-in test whose environment names no state is not
    selected, in a tier run (where its skip would be a failure) and in a
    plain run, and the run says what to set; with every variable set it runs
    in its own tier. A leg it leaves empty says so with ``--optin``."""
    monkeypatch.delenv("RSI_T_STATE_A", raising=False)
    monkeypatch.setenv("RSI_T_STATE_B", "")                              # empty counts as unset
    both = pytester.makepyfile(test_optin=OPTIN)
    for args in (["--tier", "corpus", both], [both]):
        r = run(pytester, *args)
        r.assert_outcomes(passed=1, deselected=1)
        r.stdout.fnmatch_lines(["[[]rsi optin[]] 1 opt-in test(s) not selected: set RSI_T_STATE_A, RSI_T_STATE_B*"])
    alone = pytester.makepyfile(test_alone=OPTIN.split("@pytest.mark.corpus\ndef test_other")[0]
                                + "def test_cpu(): pass\n")
    r = run(pytester, "--tier", "corpus", alone)
    assert r.ret == pytest.ExitCode.NO_TESTS_COLLECTED, r.ret
    r.stdout.fnmatch_lines(["[[]rsi nothing selected[]] after the tier and optin filters: 2 collected, "
                            "--tier corpus deselected 1, --optin RSI_T_STATE_A,RSI_T_STATE_B deselected 1"])
    monkeypatch.setenv("RSI_T_STATE_A", "/a")
    monkeypatch.setenv("RSI_T_STATE_B", "/b")
    r = run(pytester, "--tier", "corpus", both)
    r.assert_outcomes(passed=2)
    assert "[rsi optin]" not in r.stdout.str()
    assert run(pytester, "--tier", "cpu", both).ret == pytest.ExitCode.NO_TESTS_COLLECTED   # still a corpus test


def test_optin_env_reads_every_mark_and_needs_names(pytester, monkeypatch):
    """A module's pytestmark and the test's own optin_env both count; a mark
    that names nothing is a usage error, not a test that always runs. The
    declared timing count holds whether or not the environment names state."""
    monkeypatch.delenv("RSI_T_MOD", raising=False)
    monkeypatch.setenv("RSI_T_FN", "/x")
    both = pytester.makepyfile(test_marks="import pytest\npytestmark = pytest.mark.optin_env('RSI_T_MOD')\n"
                               "@pytest.mark.optin_env('RSI_T_FN')\ndef test_a(): pass\n")
    r = run(pytester, both)
    r.assert_outcomes(deselected=1)
    r.stdout.fnmatch_lines(["[[]rsi optin[]] 1 opt-in test(s) not selected: set RSI_T_MOD to run them"])
    bare = pytester.makepyfile(test_bare="import pytest\n@pytest.mark.optin_env()\ndef test_b(): pass\n")
    masked = pytester.makepyfile(test_masked="import pytest\npytestmark = pytest.mark.optin_env('RSI_T_FN')\n"
                                 "@pytest.mark.optin_env()\ndef test_c(): pass\n")
    for f in (bare, masked):                     # an inherited mark that names a set variable hides nothing
        r = run(pytester, f)
        assert r.ret == pytest.ExitCode.USAGE_ERROR, (f, r.ret)
        r.stderr.fnmatch_lines(["*optin_env needs the environment variable names it reads*"])
    timed = pytester.makepyfile(test_timed="import pytest\n@pytest.mark.timing\n"
                                "@pytest.mark.optin_env('RSI_T_MOD')\ndef test_t(): pass\n"
                                "@pytest.mark.timing\ndef test_u(): pass\n")
    r = run(pytester, "--timing", "only", "--timing-count", "2", timed)
    r.assert_outcomes(passed=1, deselected=1)


def test_an_empty_optin_module_still_fails(pytester, monkeypatch):
    """Zero work fails whatever the environment names: a module marked
    optin_env (pytestmark) that collects nothing is not deselected away."""
    monkeypatch.delenv("RSI_T_MOD", raising=False)
    empty = pytester.makepyfile(test_empty="import pytest\npytestmark = pytest.mark.optin_env('RSI_T_MOD')\n")
    for args in (["--tier", "corpus", empty], [empty]):
        r = run(pytester, *args)
        r.assert_outcomes(failed=1)


def _mutant_run(tmp_path, src, tag, controls):
    mutant = tmp_path / f"rsi_pytest_{tag}.py"
    lines = src.splitlines(keepends=True)
    hit = [i for i, ln in enumerate(lines) if ln.rstrip().endswith(f"# guard: {tag}")]
    assert len(hit) == 1, f"guard {tag!r} must tag exactly one line, found {len(hit)}"
    indent = re.match(r"\s*", lines[hit[0]]).group(0)
    lines[hit[0]] = f"{indent}pass\n"
    mutant.write_text("".join(lines))
    env = dict(os.environ, RSI_PYTEST_PLUGIN=str(mutant))
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rf", "-o", "addopts=", "-p", "no:cacheprovider",
         str(Path(__file__)), "-k", " or ".join(controls)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    failed = set(re.findall(r"^FAILED \S+::(\w+)", proc.stdout, re.M))
    return tag, [c for c in controls if c not in failed], proc.stdout[-2000:]


def test_every_guard_is_load_bearing(tmp_path):
    src = PLUGIN_PATH.read_text()
    tags = re.findall(r"# guard: ([\w-]+)$", src, re.M)
    assert sorted(tags) == sorted(GUARDS), "every guard line needs controls, and every GUARDS entry a line"
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda kv: _mutant_run(tmp_path, src, *kv), GUARDS.items()))
    stayed_green = {tag: (missed, out) for tag, missed, out in results if missed}
    assert not stayed_green, "\n".join(f"guard {t}: {m} stayed green\n{o}" for t, (m, o) in stayed_green.items())


def test_timing_tests_are_deferred_or_run_alone(pytester):
    both = pytester.makepyfile(test_both="import pytest\n@pytest.mark.timing\ndef test_budget(): pass\n"
                                         "def test_plain(): pass\n")
    run(pytester, "--tier", "cpu", both).assert_outcomes(passed=2)
    # the other kind fails if it runs: defer runs only the plain test, only just the timing one
    defer = pytester.makepyfile(test_defer="import pytest\n@pytest.mark.timing\ndef test_budget(): assert 0\n"
                                           "def test_plain(): pass\n")
    run(pytester, "--tier", "cpu", "--timing", "defer", defer).assert_outcomes(passed=1, deselected=1)
    only = pytester.makepyfile(test_only="import pytest\n@pytest.mark.timing\ndef test_budget(): pass\n"
                                         "def test_plain(): assert 0\n")
    run(pytester, "--tier", "cpu", "--timing", "only", only).assert_outcomes(passed=1, deselected=1)


def test_timing_count_must_match_the_timing_tests(pytester):
    # units.toml `timing` pins how many timing tests a leg has: a dropped mark
    # (1 selected, 2 expected) or a new one (2 selected, 1 expected) is a red
    marked = pytester.makepyfile(test_marked="import pytest\n@pytest.mark.timing\ndef test_a(): pass\n"
                                 "@pytest.mark.timing\ndef test_b(): pass\ndef test_plain(): pass\n")
    run(pytester, "--tier", "cpu", "--timing", "only", "--timing-count", "2", marked).assert_outcomes(
        passed=2, deselected=1)
    # every mark dropped: zero selected is not "no timing tests" (exit 5) when one is expected
    plain = pytester.makepyfile(test_plain="def test_a(): pass\n")
    r = run(pytester, "--tier", "cpu", "--timing", "only", "--timing-count", "1", plain)
    assert r.ret == pytest.ExitCode.USAGE_ERROR, r.ret
    for n in ("1", "3", "0"):
        r = run(pytester, "--tier", "cpu", "--timing", "only", "--timing-count", n, marked)
        assert r.ret == pytest.ExitCode.USAGE_ERROR, (n, r.ret)
        r.stderr.fnmatch_lines([f"*selected 2 timing test(s), --timing-count expects {n}*"])
    # the concurrent run checks the count it leaves out, so a unit that declares none needs no timing leg
    run(pytester, "--tier", "cpu", "--timing", "defer", "--timing-count", "2", marked).assert_outcomes(
        passed=1, deselected=2)
    for n in ("0", "5"):
        r = run(pytester, "--tier", "cpu", "--timing", "defer", "--timing-count", n, marked)
        assert r.ret == pytest.ExitCode.USAGE_ERROR, (n, r.ret)
        r.stderr.fnmatch_lines([f"*--timing defer left out 2 timing test(s), --timing-count expects {n}*"])


def test_a_worker_hands_a_wrong_timing_count_to_the_controller(pytester, monkeypatch):
    """The concurrent legs run under xdist, where a worker's UsageError reaches the controller as a bare
    crash with no reason: the worker hands the count over and the controller fails the run with pytest's
    usage-error line and exit code (never a test failure the rerun-alone could turn green)."""
    pytest.importorskip("xdist")
    pytester.makepyfile(test_marked="import pytest\n@pytest.mark.timing\ndef test_a(): pass\n"
                        "def test_b(): pass\ndef test_c(): pass\n")
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    argv = ("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2", "--tier", "cpu", "--timing", "defer")
    r = pytester.runpytest_subprocess(*argv, "--timing-count", "0")
    assert r.ret == pytest.ExitCode.USAGE_ERROR, r.stdout.str() + r.stderr.str()
    r.stderr.fnmatch_lines(["ERROR: --timing defer left out 1 timing test(s), --timing-count expects 0*"
                            "test_marked.py::test_a"])
    r.assert_outcomes(passed=2)
    assert pytester.runpytest_subprocess(*argv, "--timing-count", "1").ret == 0


def test_a_tier_the_unit_does_not_declare_fails_the_run(pytester):
    """Core's corpus test ran in no make check* target for days in 2026-10, because core's units.toml row
    declared no corpus tier. Under --tier, a test whose tier its unit does not declare fails the run
    (a usage error, never a test failure a rerun could turn green), in every tier's leg."""
    (pytester.path / "units.toml").write_text('[[unit]]\npath = "."\nname = "u"\n')
    both = pytester.makepyfile(test_both="import pytest\ndef test_cpu(): pass\n"
                               "@pytest.mark.corpus\ndef test_corpus(): pass\n")
    for t in ("cpu", "corpus"):
        r = run(pytester, "--tier", t, both)
        assert r.ret == pytest.ExitCode.USAGE_ERROR, (t, r.ret)
        r.stderr.fnmatch_lines(["ERROR: unit 'u' declares no 'corpus' tier in units.toml*test_both.py::test_corpus"])
    # declared: green
    (pytester.path / "units.toml").write_text('[[unit]]\npath = "."\nname = "u"\ntiers = ["cpu", "corpus"]\n')
    run(pytester, "--tier", "cpu", both).assert_outcomes(passed=1, deselected=1)
    # a bare run (no --tier) is not a gate leg: it says nothing
    (pytester.path / "units.toml").write_text('[[unit]]\npath = "."\nname = "u"\n')
    assert run(pytester, both).ret == 0


def test_a_test_outside_every_units_path_is_not_checked(pytester):
    """A test no units.toml row holds belongs to no unit, so no unit's tiers can leave it out (it was
    charged to the last row)."""
    (pytester.path / "units.toml").write_text('[[unit]]\npath = "sub"\nname = "u"\n')
    both = pytester.makepyfile(test_both="import pytest\ndef test_cpu(): pass\n"
                               "@pytest.mark.corpus\ndef test_corpus(): pass\n")
    run(pytester, "--tier", "cpu", both).assert_outcomes(passed=1, deselected=1)


def test_a_by_hand_test_passes_and_a_stale_entry_fails(pytester, monkeypatch):
    (pytester.path / "units.toml").write_text('[[unit]]\npath = "."\nname = "u"\n')
    monkeypatch.setitem(PLUGIN.BY_HAND_ONLY, "test_hand.py::test_silicon", "billed launches")
    hand = pytester.makepyfile(test_hand="import pytest\ndef test_cpu(): pass\n"
                               "@pytest.mark.gpu\ndef test_silicon(): pass\n")
    run(pytester, "--tier", "cpu", hand).assert_outcomes(passed=1, deselected=1)
    # renamed or deleted: an entry its file no longer collects fails, so it cannot outlive its test
    hand.write_text("import pytest\ndef test_cpu(): pass\n")
    r = run(pytester, "--tier", "cpu", hand)
    assert r.ret == pytest.ExitCode.USAGE_ERROR, r.ret
    r.stderr.fnmatch_lines(["*BY_HAND_ONLY names 'test_hand.py::test_silicon', which its file no longer*"])
    # a run that selects less than the whole file cannot tell, so it says nothing
    assert run(pytester, "--tier", "cpu", "-k", "test_cpu", hand).ret == 0
    assert run(pytester, "--tier", "cpu", f"{hand}::test_cpu").ret == 0


def test_a_worker_hands_an_undeclared_tier_to_the_controller(pytester, monkeypatch):
    pytest.importorskip("xdist")
    (pytester.path / "units.toml").write_text('[[unit]]\npath = "."\nname = "u"\n')
    pytester.makepyfile(test_both="import pytest\ndef test_a(): pass\ndef test_b(): pass\n"
                        "@pytest.mark.corpus\ndef test_corpus(): pass\n")
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2",
                                      "--tier", "cpu")
    assert r.ret == pytest.ExitCode.USAGE_ERROR, r.stdout.str() + r.stderr.str()
    r.stderr.fnmatch_lines(["ERROR: unit 'u' declares no 'corpus' tier*test_both.py::test_corpus"])


def test_a_red_run_says_its_load_and_how_to_rerun_alone(pytester):
    """Agents read their reds in bare runs: a red run ends with its load and the command that reruns the reds
    alone (one that passes alone is still a bug to file); a green run says neither."""
    (pytester.path / "units.toml").write_text('[[unit]]\npath = "."\nname = "u"\n')
    red = pytester.makepyfile(test_red="import pytest\ndef test_ok(): pass\ndef test_bad(): assert 0\n"
                                       "@pytest.mark.timing\ndef test_budget(): assert 0\n")
    r = run(pytester, red)
    r.assert_outcomes(passed=1, failed=2)
    r.stdout.fnmatch_lines([
        "[[]rsi load[]] 2 failed at load */* (1 marked timing): *; rerun them alone: "
        "* -m pytest -p no:cacheprovider* test_red.py::test_bad test_red.py::test_budget"])
    # the rerun command works pasted anywhere: it says where to run
    alone = next(ln for ln in r.stdout.lines if ln.startswith("[rsi load]")).split("rerun them alone: ", 1)[1]
    p = subprocess.run(["bash", "-c", alone], cwd="/", capture_output=True, text=True, timeout=300)
    assert p.returncode == 1 and "2 failed" in p.stdout, (alone, p.stdout[-2000:])
    green = run(pytester, red, "-k", "ok").stdout.str()
    assert "[rsi load]" not in green, green


_MIX = ("import pytest\ndef test_plain(): pass\n"
        "@pytest.mark.timing\ndef test_budget(): assert 0, 'the budget broke'\n")


def _plugin_copy_for_xdist(pytester, monkeypatch) -> tuple:
    """The plugin under test as a module an xdist subprocess loads (a mutant's file name is no
    module name): the arguments that load it."""
    pytest.importorskip("xdist")
    import shutil
    shutil.copy(PLUGIN_PATH, pytester.path / "rsi_plugin_copy.py")
    monkeypatch.setenv("PYTHONPATH", str(pytester.path))
    return ("-p", "rsi_plugin_copy", "-p", "no:cacheprovider")


def _outcomes(r) -> dict:
    return {k: v for k, v in r.parseoutcomes().items() if k in ("passed", "failed")}


def test_a_parallel_run_runs_its_timing_tests_unless_told_otherwise(pytester, monkeypatch):
    """--timing all is the default: a parallel run of both kinds runs the timing test and is red
    on it, with no terminal and in a JUnit report too (an auto default exited 0 there, the
    failing timing test never run)."""
    import xml.etree.ElementTree as ET
    args = _plugin_copy_for_xdist(pytester, monkeypatch)
    mix = pytester.makepyfile(test_mix=_MIX)
    report = pytester.path / "r.xml"
    r = pytester.runpytest_subprocess(*args, "-n", "2", "-p", "no:terminal", "--junitxml", str(report), mix)
    assert r.ret == pytest.ExitCode.TESTS_FAILED, r.stdout.str()
    assert sorted(c.get("name") for c in ET.parse(report).getroot().iter("testcase")) == [
        "test_budget", "test_plain"]


def test_timing_auto_leaves_them_out_of_a_parallel_run_and_fails_it(pytester, monkeypatch):
    """--timing auto: a parallel run of both kinds leaves the timing test out (its budget would
    time the crowd) and is red for it, with no terminal too. The command it prints runs
    them alone from any directory, though the run started outside its rootdir. A serial run,
    and a parallel run of timing tests only, run them."""
    args = _plugin_copy_for_xdist(pytester, monkeypatch)
    unit = pytester.mkdir("unit")
    (unit / "test_mix.py").write_text(_MIX)
    r = pytester.runpytest_subprocess(*args, "-n", "2", "--timing", "auto", "unit/test_mix.py")
    assert _outcomes(r) == {"passed": 1} and r.ret == pytest.ExitCode.TESTS_FAILED, r.stdout.str()
    line = next((ln for ln in r.stdout.lines if ln.startswith("[rsi timing]")), "")
    assert line.startswith("[rsi timing] 1 timing test(s) left out of this parallel run"), r.stdout.str()
    follow = line.split("until they pass alone: ", 1)[-1]
    p = subprocess.run(["bash", "-c", follow], cwd="/", capture_output=True, text=True, timeout=300)
    assert p.returncode == 1 and "1 failed" in p.stdout and "test_budget" in p.stdout, \
        (follow, p.stdout[-2000:])
    quiet = pytester.runpytest_subprocess(*args, "-n", "2", "--timing", "auto", "-p", "no:terminal",
                                          "unit/test_mix.py")
    assert quiet.ret == pytest.ExitCode.TESTS_FAILED, quiet.stdout.str()
    serial = pytester.runpytest_subprocess(*args, "--timing", "auto", "unit/test_mix.py")
    assert _outcomes(serial) == {"passed": 1, "failed": 1}, serial.stdout.str()
    (unit / "test_only.py").write_text("import pytest\n@pytest.mark.timing\ndef test_t(): pass\n")
    only = pytester.runpytest_subprocess(*args, "-n", "2", "--timing", "auto", "unit/test_only.py")
    assert _outcomes(only) == {"passed": 1} and only.ret == pytest.ExitCode.OK, only.stdout.str()


def test_timing_auto_keeps_what_m_or_k_selected(pytester, monkeypatch):
    """-m timing or -k budget picks the timing test out of a mixed file: --timing auto judges what
    is left after them and runs it (judged before them, it left it out and ran nothing: exit 5)."""
    args = _plugin_copy_for_xdist(pytester, monkeypatch)
    mix = pytester.makepyfile(test_mix=_MIX)
    for pick in (("-m", "timing"), ("-k", "budget")):
        r = pytester.runpytest_subprocess(*args, "-n", "2", "--timing", "auto", *pick, mix)
        assert r.ret == pytest.ExitCode.TESTS_FAILED and _outcomes(r) == {"failed": 1}, (pick, r.stdout.str())


def test_a_deferred_timing_test_still_keeps_its_tier(pytester):
    # --timing only never widens the tier: a gpu timing test stays out of cpu
    pytester.makepyfile("import pytest\n@pytest.mark.timing\n@pytest.mark.gpu\ndef test_g(): pass\n"
                        "@pytest.mark.timing\ndef test_c(): pass\n")
    run(pytester, "--tier", "cpu", "--timing", "only").assert_outcomes(passed=1, deselected=1)


# ── durations, --fast and --slow ─────────────────────────────────────────────

SPEED = "def test_quick(): pass\ndef test_slow(): pass\ndef test_new(): pass\n"


def _durations(pytester, monkeypatch, table):
    d = pytester.path / "durations"
    d.mkdir(exist_ok=True)
    (d / "unit.json").write_text(json.dumps({"version": 1, "tests": table}))
    monkeypatch.setenv("RSI_DURATIONS_DIR", str(d))
    return d


def test_fast_deselects_the_recorded_slow_tests(pytester, monkeypatch):
    pytester.makepyfile(test_speed=SPEED)
    _durations(pytester, monkeypatch, {"test_speed.py::test_quick": 0.1, "test_speed.py::test_slow": 9.0})
    r = run(pytester, "--tier", "cpu", "--fast")
    r.assert_outcomes(passed=2, deselected=1)   # test_new has no record: it runs
    r.stdout.fnmatch_lines(["*[[]rsi --fast=2[]] deselected 1 slow test(s)*9s in all*run them:*--slow=2"])
    # a threshold above the slow test's record keeps it
    run(pytester, "--tier", "cpu", "--fast=10").assert_outcomes(passed=3)


def test_slow_runs_only_the_recorded_slow_tests(pytester, monkeypatch):
    pytester.makepyfile(test_speed=SPEED)
    _durations(pytester, monkeypatch, {"test_speed.py::test_quick": 0.1, "test_speed.py::test_slow": 9.0})
    run(pytester, "--tier", "cpu", "--slow").assert_outcomes(passed=1, deselected=2)
    r = run(pytester, "--fast", "--slow")
    assert r.ret == pytest.ExitCode.USAGE_ERROR


def test_record_durations_merges_repo_relative_keys(pytester, monkeypatch):
    pytester.makepyfile(test_speed=SPEED)
    d = _durations(pytester, monkeypatch, {"test_speed.py::test_slow": 9.0, "gone.py::test_x": 1.0})
    run(pytester, "--record-durations", "-k", "quick or new").assert_outcomes(passed=2, deselected=1)
    got = json.loads((d / f"{pytester.path.name}.json").read_text())["tests"]
    assert set(got) == {"test_speed.py::test_quick", "test_speed.py::test_new"}
    assert all(isinstance(v, float) and v >= 0 for v in got.values())
    # the other unit file is untouched: a partial run only adds what it ran
    assert json.loads((d / "unit.json").read_text())["tests"]["test_speed.py::test_slow"] == 9.0


def test_record_durations_records_the_tier_that_owns_each_test(pytester, monkeypatch):
    """make quick prices a cpu leg by its cpu tests alone (affected.load_test_durations), so the
    durations file says each test's tier, as the plugin assigns it: by mark, by a fixture's tier
    (FIXTURE_TIER), the most demanding first. A run of one tier keeps the other tiers' records."""
    pytester.makepyfile(test_tiers="import pytest\n\n@pytest.fixture\ndef browser():\n    return 1\n\n"
                                   "def test_c(): pass\n@pytest.mark.corpus\ndef test_k(): pass\n"
                                   "def test_b(browser): pass\n"
                                   # a parametrize id is a keyword, not a mark
                                   "@pytest.mark.parametrize('x', ['gpu'])\ndef test_p(x): pass\n")
    d = _durations(pytester, monkeypatch, {})
    run(pytester, "--record-durations").assert_outcomes(passed=4)
    got = json.loads((d / f"{pytester.path.name}.json").read_text())
    assert got["tiers"] == {"test_tiers.py::test_c": "cpu", "test_tiers.py::test_k": "corpus",
                            "test_tiers.py::test_b": "browser", "test_tiers.py::test_p[gpu]": "cpu"}, got
    run(pytester, "--record-durations", "--tier", "cpu").assert_outcomes(passed=2, deselected=2)
    got = json.loads((d / f"{pytester.path.name}.json").read_text())
    assert got["tiers"]["test_tiers.py::test_b"] == "browser" and len(got["tiers"]) == 4, got


def test_a_test_whose_pass_the_gate_cache_reused_records_no_seconds(pytester, monkeypatch):
    """A gate row whose stored PASS rsi_core.gatecache reused ran nothing, and says so during its call (sass-isa's
    test_gates.py). Its setup report, which came first, must not leave its fraction of a second either: merged
    over the gate's recorded minutes, it would make the longest-first order start the gate last when it next runs."""
    pytester.makepyfile(test_reuse="import time\nimport pytest\n\n@pytest.fixture\ndef slow():\n    time.sleep(0.2)\n\n"
                                   "def test_reused(slow, request):\n"
                                   "    request.node.user_properties.append(('gatecache', 'reused'))\n\n"
                                   "def test_ran(slow):\n    pass\n")
    d = pytester.path / "durations"
    d.mkdir()
    (d / f"{pytester.path.name}.json").write_text(json.dumps({"version": 1, "tests": {
        "test_reuse.py::test_reused": 680.0}}))
    monkeypatch.setenv("RSI_DURATIONS_DIR", str(d))
    run(pytester, "--record-durations").assert_outcomes(passed=2)
    tests = json.loads((d / f"{pytester.path.name}.json").read_text())["tests"]
    assert tests["test_reuse.py::test_reused"] == 680.0 and tests["test_reuse.py::test_ran"] >= 0.2, tests


def test_rotate_runs_a_recorded_slow_test_in_one_slot_of_n(pytester, monkeypatch):
    """The regular tier's sample: a quick or unrecorded test runs in every slot, a slow one in its own only,
    and the leg writes what it left out beside its progress file."""
    pytester.makepyfile(test_speed=SPEED)
    _durations(pytester, monkeypatch, {"test_speed.py::test_quick": 0.1, "test_speed.py::test_slow": 9.0})
    left = pytester.path / ("leg" + PLUGIN.ROTATED_SUFFIX)
    monkeypatch.setenv("RSI_PROGRESS_FILE", str(pytester.path / "leg.progress"))
    monkeypatch.delenv("RSI_PROGRESS_OWNER", raising=False)     # this test's own leg owns another file
    mine = PLUGIN.rotate_slot("test_speed.py::test_slow", 8)
    ran = []
    for k in range(8):
        r = run(pytester, "--tier", "cpu", f"--rotate={k}/8")
        if k == mine:
            r.assert_outcomes(passed=3)
            assert left.read_text() == ""
        else:
            r.assert_outcomes(passed=2, deselected=1)
            r.stdout.fnmatch_lines([f"*[[]rsi --rotate {k}/8[]] left 1 slow test(s) to the other slots*9s in all*"])
            assert left.read_text() == "test_speed.py::test_slow\n"
        ran.append(k == mine)
    assert ran.count(True) == 1
    # the one slot of one, which testing/tier.py --whole-tier gives a tier a regular run runs whole: every test runs,
    # and the leg still writes its (empty) list of the tests it left out, which every reader of a regular run expects
    left.write_text("stale\n")
    run(pytester, "--tier", "cpu", "--rotate=0/1").assert_outcomes(passed=3)
    assert left.read_text() == ""


def _collected(result) -> list[str]:
    """The test ids a ``--collect-only -q`` run listed, in its order."""
    return [ln for ln in result.stdout.lines if "::" in ln and not ln.startswith(("[", "="))]


#: six files of three tests, one of them a timing test, named so that each part of 2 and of 3 holds a file
PARTED = {f"test_m{n}": "import pytest\ndef test_a(): pass\ndef test_b(): pass\n"
          + ("@pytest.mark.timing\ndef test_t(): pass\n" if n == 0 else "def test_c(): pass\n") for n in range(6)}


def test_the_parts_of_a_leg_run_each_test_once_by_file(pytester):
    """testing/tier.py splits a heavy unit's leg into units.toml `parts`: each part runs the files whose path hashes
    to it, so a file's tests stay in one leg, and the parts together run every test the leg ran, each once."""
    pytester.makepyfile(**PARTED)
    argv = ("--tier", "cpu", "--timing", "defer", "--timing-count", "1")
    whole = _collected(run(pytester, *argv, "--collect-only", "-q"))
    assert len(whole) == 17 and len(set(whole)) == 17, whole
    for n in (2, 3):
        parts = []
        for k in range(1, n + 1):
            r = run(pytester, *argv, "--collect-only", "-q", f"--part={k}/{n}")
            assert r.ret == 0, r.stdout.str() + r.stderr.str()
            parts.append(_collected(r))
            assert {t.split("::")[0] for t in parts[-1]} == {f"test_m{i}.py" for i in range(6)
                                                              if PLUGIN.file_part(f"test_m{i}.py", n) == k}
        assert all(len(p) < len(whole) for p in parts), (n, parts)
        assert sorted(t for p in parts for t in p) == sorted(whole), (n, parts)    # each test in exactly one part
    k = PLUGIN.file_part("test_m1.py", 2)
    r = run(pytester, *argv, f"--part={k}/2")
    r.assert_outcomes(passed=len([t for t in whole if PLUGIN.file_part(t.split("::")[0], 2) == k]),
                      deselected=18 - len([t for t in whole if PLUGIN.file_part(t.split("::")[0], 2) == k]))


def test_an_absent_part_changes_nothing_in_collection(pytester):
    """A leg that units.toml does not split carries no --part, and its collection is what it was: every test
    selected, in the same order, and no part in the filter record."""
    pytester.makepyfile(**PARTED)
    argv = ("--tier", "cpu", "--timing", "defer", "--timing-count", "1")
    plain = run(pytester, *argv, "--collect-only", "-q")
    one = run(pytester, *argv, "--collect-only", "-q", "--part=1/1")
    assert _collected(plain) == _collected(one) and len(_collected(plain)) == 17
    assert "--part" not in plain.stdout.str() + plain.stderr.str()
    run(pytester, *argv).assert_outcomes(passed=17, deselected=1)


def test_a_part_keeps_the_whole_timing_count_and_refuses_a_bad_value(pytester):
    """Each part checks the unit's declared timing count against the whole collection, which it collects whole,
    so a dropped or added timing mark is red in every part, and a part leaves its timing tests to the timing leg."""
    pytester.makepyfile(**PARTED)
    timed = PLUGIN.file_part("test_m0.py", 2)
    for k in (1, 2):
        ok = run(pytester, "--tier", "cpu", "--timing", "defer", "--timing-count", "1", f"--part={k}/2")
        assert ok.ret == 0, (k, ok.stdout.str())
        r = run(pytester, "--tier", "cpu", "--timing", "defer", "--timing-count", "2", f"--part={k}/2")
        assert r.ret == pytest.ExitCode.USAGE_ERROR, (k, r.ret)
        r.stderr.fnmatch_lines(["*--timing defer left out 1 timing test(s), --timing-count expects 2*"])
    assert run(pytester, "--tier", "cpu", "--timing", "only", f"--part={timed}/2").ret == 0
    for bad in ("0/2", "3/2", "1", "a/b"):
        r = run(pytester, "--tier", "cpu", f"--part={bad}")
        assert r.ret == pytest.ExitCode.USAGE_ERROR, (bad, r.ret)
        r.stderr.fnmatch_lines([f"*--part {bad}: K/N with 1 <= K <= N*"])


def test_rotate_always_runs_what_the_keep_list_names(pytester, monkeypatch):
    pytester.makepyfile(test_speed=SPEED + "import pytest\n@pytest.mark.parametrize('n', [1, 2])\n"
                        "def test_case(n): pass\n", test_other="def test_o(): pass\n")
    slow = ["test_speed.py::test_slow", "test_speed.py::test_case[1]", "test_speed.py::test_case[2]",
            "test_other.py::test_o"]
    _durations(pytester, monkeypatch, {k: 9.0 for k in slow})
    k = next(k for k in range(8) if all(PLUGIN.rotate_slot(t, 8) != k for t in slow))   # a slot that holds none
    run(pytester, "--tier", "cpu", f"--rotate={k}/8").assert_outcomes(passed=2, deselected=4)
    keep = pytester.path / PLUGIN.ROTATE_KEEP
    keep.parent.mkdir()
    for lines, passed in (("# a comment\ntest_other.py\n", 3), ("test_speed.py::test_case\n", 4),
                          ("test_speed.py::test_case[2]\n", 3), ("test_speed.py::test_s\n", 2)):
        keep.write_text(lines)
        run(pytester, "--tier", "cpu", f"--rotate={k}/8").assert_outcomes(passed=passed, deselected=6 - passed)
    # make quick never lets the sample leave a run nothing
    keep.write_text("")
    run(pytester, "--tier", "cpu", f"--rotate={k}/8", "--rotate-never-empty", "test_other.py").assert_outcomes(passed=1)
    run(pytester, "--tier", "cpu", f"--rotate={k}/8", "test_other.py").assert_outcomes(deselected=1)
    # make quick names a changed test file for one run
    run(pytester, "--tier", "cpu", f"--rotate={k}/8", "--rotate-keep", "test_other.py").assert_outcomes(passed=3, deselected=3)


def test_only_test_runs_the_named_test_of_its_file_or_the_whole_file_when_none_matches(pytester):
    """make quick's browser smokes (testing/essential.txt): --only-test keeps the named test of its file (every case
    of it, one case, or a class's tests) and leaves other files whole. A name no test of the file matches (a rename,
    or a test the tier filter left out) runs the whole file, so a stale name never fails or empties the run."""
    pytester.makepyfile(test_ui="import pytest\n@pytest.mark.parametrize('p', ['a/b', 'c'])\ndef test_one(p): pass\n"
                                "def test_two(): pass\nclass TestK:\n    def test_three(self): pass\n",
                        test_other="def test_o(): pass\n",
                        test_mix="import pytest\n@pytest.mark.gpu\ndef test_g(): pass\ndef test_c(): pass\n")
    files = ("test_ui.py", "test_other.py")
    for ids, passed in ((["test_ui.py::test_one"], 3), (["test_ui.py::test_one[a/b]"], 2),
                        (["test_ui.py::TestK::test_three"], 2), (["test_ui.py::TestK"], 2),
                        (["test_ui.py::test_two", "test_ui.py::test_one[c]"], 3),
                        (["test_ui.py::test_gone"], 5), (["test_ui.py::test_one[gone]"], 5),
                        # one stale id of two runs the whole file, so a stale smoke never hides beside a live one
                        (["test_ui.py::test_two", "test_ui.py::test_gone"], 5)):
        args = [x for i in ids for x in ("--only-test", i)]
        run(pytester, "--tier", "cpu", *args, *files).assert_outcomes(passed=passed, deselected=5 - passed)
    run(pytester, "--tier", "cpu", "--only-test", "test_mix.py::test_g", "test_mix.py").assert_outcomes(
        passed=1, deselected=1)
    # an id that names one case takes only that case, not a longer id that starts with it
    pytester.makepyfile(test_ids="import pytest\n@pytest.mark.parametrize('p', ['x', 'y'], ids=['default', "
                                 "'default][extra'])\ndef test_s(p): pass\n")
    run(pytester, "--tier", "cpu", "--only-test", "test_ids.py::test_s[default]", "test_ids.py").assert_outcomes(
        passed=1, deselected=1)


def test_rotate_never_leaves_out_a_tree_scan(pytester, monkeypatch):
    """A test that reads the tree it checks, rather than importing it, is reached by no diff, and a sample that
    left the import ratchet out of a quick and a full let it stay red on main. A slow tree_scan test runs
    in every slot and is never in the leg's rotated list, whether the mark is its own, its class's or its
    module's; the same leg still samples a slow test without the mark."""
    pytester.makepyfile(test_scan="import pytest\n\n@pytest.mark.tree_scan\ndef test_ratchet(): pass\n\n"
                                  "@pytest.mark.tree_scan\nclass TestLayers:\n    def test_table(self): pass\n\n"
                                  "def test_slow(): pass\n",
                        test_lint="import pytest\npytestmark = pytest.mark.tree_scan\n\ndef test_tree(): pass\n")
    slow = ["test_scan.py::test_ratchet", "test_scan.py::TestLayers::test_table", "test_scan.py::test_slow",
            "test_lint.py::test_tree"]
    _durations(pytester, monkeypatch, {k: 9.0 for k in slow})
    left = pytester.path / ("leg" + PLUGIN.ROTATED_SUFFIX)
    monkeypatch.setenv("RSI_PROGRESS_FILE", str(pytester.path / "leg.progress"))
    monkeypatch.delenv("RSI_PROGRESS_OWNER", raising=False)     # this test's own leg owns another file
    mine = PLUGIN.rotate_slot("test_scan.py::test_slow", 8)
    for k in range(8):
        r = run(pytester, "--tier", "cpu", f"--rotate={k}/8")
        r.assert_outcomes(passed=4 if k == mine else 3, deselected=0 if k == mine else 1)
        assert left.read_text() == ("" if k == mine else "test_scan.py::test_slow\n"), k


def test_vouched_leaves_out_only_the_tree_scans_of_files_that_name_the_mark(pytester):
    """--vouched tree_scan is for a caller that has already run the unit's tree scans on this very tree, so each
    check runs once.
    It leaves out each test that carries the mark, its own, its class's or its module's, in a file that names the mark,
    as a tree scan picks them. A test that takes the mark from a class it imports runs, since such a scan never
    collected its file, and so does every test without the mark. A run it empties says which filter did."""
    pytester.makepyfile(test_scan="import pytest\n\n@pytest.mark.tree_scan\ndef test_ratchet(): pass\n\n"
                                  "@pytest.mark.tree_scan\nclass TestLayers:\n    def test_table(self): pass\n\n"
                                  "def test_plain(): pass\n",
                        test_lint="import pytest\npytestmark = pytest.mark.tree_scan\n\ndef test_tree(): pass\n",
                        test_heir="from test_scan import TestLayers\n")
    run(pytester, "--tier", "cpu").assert_outcomes(passed=5)
    run(pytester, "--tier", "cpu", "--vouched", "tree_scan").assert_outcomes(passed=2, deselected=3)
    r = run(pytester, "--tier", "cpu", "--vouched", "tree_scan", "test_lint.py")
    r.assert_outcomes(deselected=1)
    r.stdout.fnmatch_lines(["[[]rsi nothing selected[]] after the vouched filter: 1 collected, "
                            "--vouched tree_scan deselected 1"])


def test_rotate_refuses_a_slot_it_cannot_read(pytester):
    pytester.makepyfile("def test_a(): pass\n")
    for bad in ("8/8", "x", "1"):
        r = run(pytester, f"--rotate={bad}")
        assert r.ret == pytest.ExitCode.USAGE_ERROR, bad
        r.stderr.fnmatch_lines([f"*--rotate {bad}: K/N with 0 <= K < N*"])


#: a slow timing test, an opt-in timing test and a plain one: a --timing defer leg's timing leg selects none of
#: them when the sample (--rotate) leaves the slow one to another slot and RSI_T_TIMED is unset
TIMED = ("import pytest\n@pytest.mark.timing\ndef test_slow(): pass\n"
         "@pytest.mark.timing\n@pytest.mark.optin_env('RSI_T_TIMED')\ndef test_opt(): pass\n"
         "def test_plain(): pass\n")


def _timing_record(pytester, monkeypatch):
    """The path of a --timing defer leg's record of its timing leg, with the leg's progress file set."""
    monkeypatch.setenv("RSI_PROGRESS_FILE", str(pytester.path / "leg.progress"))
    monkeypatch.delenv("RSI_PROGRESS_OWNER", raising=False)     # this test's own leg owns another file
    return pytester.path / ("leg" + PLUGIN.TIMING_SUFFIX)


def test_a_deferring_leg_records_what_its_timing_leg_selects(pytester, monkeypatch):
    """A --timing defer leg puts its timing tests through the filters after --timing and writes what they keep
    beside its progress file: in every slot and environment exactly the tests its timing leg (--timing only)
    runs, and when that is none, the lines that leg prints (tier.timing_leg_empty then never launches it). The
    record also names what the timing leg's sample leaves out and the recorded seconds the filters read."""
    pytester.makepyfile(test_timed=TIMED)
    _durations(pytester, monkeypatch, {"test_timed.py::test_slow": 9.0})
    monkeypatch.setenv("RSI_DURATIONS_DIR", "durations")   # relative, to the leg's own cwd: the record says it whole
    record = _timing_record(pytester, monkeypatch)
    left = pytester.path / ("leg" + PLUGIN.ROTATED_SUFFIX)
    mine = PLUGIN.rotate_slot("test_timed.py::test_slow", 4)
    empties = 0
    for k in range(4):
        for opt in ("", "1"):
            monkeypatch.setenv("RSI_T_TIMED", opt)
            record.unlink(missing_ok=True)
            run(pytester, "--tier", "cpu", "--timing", "defer", "--timing-count", "2", f"--rotate={k}/4").assert_outcomes(
                passed=1, deselected=2)
            got = json.loads(record.read_text())
            # the leg's own list names only its own tests; the record says what the timing leg's sample leaves out,
            # and the seconds it read, which the tier checks again before it trusts the record
            assert left.read_text() == "", (k, left.read_text())
            assert got["rotated"] == ["test_timed.py::test_slow"] * (k != mine), (k, got)
            assert got["seconds"] == {"test_timed.py::test_slow": 9.0, "test_timed.py::test_opt": None}, got
            assert got["durations_dir"] == str(pytester.path / "durations"), got
            r = run(pytester, "--tier", "cpu", "--timing", "only", "--timing-count", "2", f"--rotate={k}/4")
            ran = sorted(rep.nodeid for rep in r.reprec.getreports("pytest_runtest_logreport") if rep.when == "call")
            want = [t for t, kept in (("test_timed.py::test_opt", opt), ("test_timed.py::test_slow", k == mine)) if kept]
            assert sorted(got["selected"]) == ran == want, (k, opt, got)
            emptied = [ln.removeprefix("[rsi nothing selected] ") for ln in r.outlines
                       if ln.startswith("[rsi nothing selected] ")]
            assert [got["emptied"]] == emptied if not ran else got["emptied"] is None, (k, opt, got, r.outlines)
            assert got["optin"] == [ln for ln in r.outlines if ln.startswith("[rsi optin] ")], (k, opt, got)
            empties += not ran
    assert empties == 3
    # the concurrent leg's own run is as before: its timing tests are not its own to sample or opt in
    monkeypatch.setenv("RSI_T_TIMED", "")
    r = run(pytester, "--tier", "cpu", "--timing", "defer", f"--rotate={(mine + 1) % 4}/4")
    r.assert_outcomes(passed=1, deselected=2)
    assert not [ln for ln in r.outlines if ln.startswith(("[rsi optin]", "[rsi nothing selected]"))], r.outlines


def test_a_deferring_leg_records_nothing_it_cannot_vouch_for(pytester, monkeypatch):
    """No record, so the tier runner launches the timing leg as before: after a collection error (a module that
    fails to import hides its timing tests), a wrong timing count, a refused opt-in mark, or with no progress
    file; and a leg that keeps its timing tests (--timing only, all) writes none either."""
    pytester.makepyfile(test_timed=TIMED)
    _durations(pytester, monkeypatch, {"test_timed.py::test_slow": 9.0})
    k = (PLUGIN.rotate_slot("test_timed.py::test_slow", 4) + 1) % 4
    monkeypatch.delenv("RSI_T_TIMED", raising=False)
    leg = ["--tier", "cpu", "--timing", "defer", "--timing-count", "2", f"--rotate={k}/4"]
    record = _timing_record(pytester, monkeypatch)
    run(pytester, *leg).assert_outcomes(passed=1, deselected=2)
    assert json.loads(record.read_text())["selected"] == []     # the control: this leg records an empty one
    broken = pytester.makepyfile(test_broken="import pytest\nimport no_such_module_rsi\n"
                                 "@pytest.mark.timing\ndef test_t(): pass\n")
    record.unlink()
    r = run(pytester, *leg)
    assert r.ret == pytest.ExitCode.INTERRUPTED and not record.exists(), r.ret
    broken.unlink()
    for bad in (["--timing-count", "3"], ["--timing", "only"], ["--timing", "all"]):
        run(pytester, *leg, *bad)
        assert not record.exists(), bad
    refused = pytester.makepyfile(test_refused="import pytest\n@pytest.mark.timing\n@pytest.mark.optin_env()\n"
                                  "def test_t(): pass\n")
    run(pytester, *leg[:-3], "--timing-count", "3", leg[-1]).assert_outcomes(passed=1, deselected=3)
    assert not record.exists()
    refused.unlink()
    monkeypatch.delenv("RSI_PROGRESS_FILE")
    run(pytester, *leg).assert_outcomes(passed=1, deselected=2)
    assert not record.exists()


def test_a_deferring_leg_under_xdist_records_its_timing_leg_once(pytester, monkeypatch):
    pytest.importorskip("xdist")
    pytester.makepyfile(test_timed=TIMED + "".join(f"def test_p{i}(): pass\n" for i in range(6)))
    _durations(pytester, monkeypatch, {"test_timed.py::test_slow": 9.0})
    record = _timing_record(pytester, monkeypatch)
    monkeypatch.setenv("RSI_T_TIMED", "1")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PLUGIN_PATH.parent), os.environ.get("PYTHONPATH", "")]))
    k = (PLUGIN.rotate_slot("test_timed.py::test_slow", 4) + 1) % 4
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2", "--tier", "cpu",
                                      "--timing", "defer", "--timing-count", "2", f"--rotate={k}/4")
    r.assert_outcomes(passed=7)
    assert json.loads(record.read_text())["selected"] == ["test_timed.py::test_opt"]
    # a worker's wrong timing count reaches the controller as a usage error: no record of what it miscounted
    record.unlink()
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2", "--tier", "cpu",
                                      "--timing", "defer", "--timing-count", "3", f"--rotate={k}/4")
    assert r.ret == pytest.ExitCode.USAGE_ERROR and not record.exists(), r.ret


def test_rotate_under_xdist_counts_what_the_workers_left(pytester, monkeypatch):
    pytest.importorskip("xdist")
    pytester.makepyfile(test_speed=SPEED + "".join(f"def test_p{i}(): pass\n" for i in range(6)))
    _durations(pytester, monkeypatch, {"test_speed.py::test_slow": 9.0})
    left = pytester.path / ("leg" + PLUGIN.ROTATED_SUFFIX)
    monkeypatch.setenv("RSI_PROGRESS_FILE", str(pytester.path / "leg.progress"))
    monkeypatch.delenv("RSI_PROGRESS_OWNER", raising=False)     # this test's own leg owns another file
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PLUGIN_PATH.parent), os.environ.get("PYTHONPATH", "")]))
    k = (PLUGIN.rotate_slot("test_speed.py::test_slow", 8) + 1) % 8
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2", "--tier", "cpu",
                                      f"--rotate={k}/8")
    r.assert_outcomes(passed=8)
    r.stdout.fnmatch_lines([f"*[[]rsi --rotate {k}/8[]] left 1 slow test(s)*"])
    assert left.read_text() == "test_speed.py::test_slow\n"


def test_fast_under_xdist_deselects_alike_in_every_worker(pytester, monkeypatch):
    """The tier's legs run under xdist: the controller hands every worker one
    durations table, and the summary still counts what --fast left out."""
    pytest.importorskip("xdist")
    pytester.makepyfile(test_speed=SPEED + "".join(f"def test_p{i}(): pass\n" for i in range(6)))
    d = _durations(pytester, monkeypatch, {"test_speed.py::test_slow": 9.0})
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PLUGIN_PATH.parent), os.environ.get("PYTHONPATH", "")]))
    plugin = PLUGIN_PATH.stem
    r = pytester.runpytest_subprocess("-p", plugin, "-p", "no:cacheprovider", "-n", "2", "--tier", "cpu",
                                      "--fast", "--record-durations")
    r.assert_outcomes(passed=8)
    r.stdout.fnmatch_lines(["*[[]rsi --fast=2[]] deselected 1 slow test(s)*"])
    got = json.loads((d / f"{pytester.path.name}.json").read_text())["tests"]
    assert "test_speed.py::test_p5" in got and "test_speed.py::test_slow" not in got


@pytest.mark.parametrize("junk", ['{"tests": ["not-a-map"]}', '["x"]', '{"tests": {"t.py::a": "9"}}', "{torn",
                                  '{"tests": {"test_speed.py::test_quick": 1e999}}',
                                  '{"tests": {"test_speed.py::test_quick": 1' + "0" * 310 + '}}'])
def test_a_malformed_durations_file_never_changes_a_verdict(pytester, monkeypatch, junk):
    """Durations are a hint: every tier leg records them, so a bad file must
    neither fail the leg nor feed --fast a bogus number."""
    pytester.makepyfile(test_speed=SPEED)
    d = pytester.path / "durations"
    d.mkdir()
    (d / f"{pytester.path.name}.json").write_text(junk)
    (d / "other.json").write_text(junk)
    monkeypatch.setenv("RSI_DURATIONS_DIR", str(d))
    r = run(pytester, "--tier", "cpu", "--record-durations")
    r.assert_outcomes(passed=3)
    assert r.ret == 0
    got = json.loads((d / f"{pytester.path.name}.json").read_text())["tests"]
    assert set(got) == {"test_speed.py::test_quick", "test_speed.py::test_slow", "test_speed.py::test_new"}
    run(pytester, "--tier", "cpu", "--fast").assert_outcomes(passed=3)   # nothing bogus deselected


def test_a_durations_dir_that_cannot_be_written_warns(pytester, monkeypatch):
    pytester.makepyfile(test_speed=SPEED)
    monkeypatch.setenv("RSI_DURATIONS_DIR", "/proc/rsi-no-such-dir")
    r = run(pytester, "--tier", "cpu", "--record-durations")
    r.assert_outcomes(passed=3)
    assert r.ret == 0 and "[rsi --record-durations] not recorded" in r.stderr.str()


def test_a_loaded_run_only_adds_and_lowers_recorded_seconds(pytester, monkeypatch):
    """Seconds measured on a busy box are partly the box's: they must not replace a quiet run's, which
    --fast, the -n sizing and longest-first read. They still add a new test, and lower a figure that a
    test now beats even under load."""
    pytester.makepyfile(test_speed="import time\ndef test_quick(): pass\n"
                                   "def test_slow(): time.sleep(0.05)\ndef test_new(): pass\n")
    d = _durations(pytester, monkeypatch, {})
    unit = d / f"{pytester.path.name}.json"
    quiet = {"test_speed.py::test_quick": 50.0, "test_speed.py::test_slow": 0.001}
    unit.write_text(json.dumps({"version": 1, "tests": quiet}))
    def busy_at_the_start():   # the box was busy when the run started and quiet when it ended
        start = sys._getframe(1).f_code.co_name == "pytest_sessionstart"
        return PLUGIN.QUIET_LOAD_PER_CORE * (5 if start else 0.5)
    monkeypatch.setattr(PLUGIN, "_load_per_core", busy_at_the_start)
    r = run(pytester, "--record-durations")
    r.assert_outcomes(passed=3)
    got = json.loads(unit.read_text())["tests"]
    assert got["test_speed.py::test_slow"] == 0.001, got        # the loaded 0.05 s does not replace it
    assert got["test_speed.py::test_quick"] < 50.0, got         # beaten under load: lowered
    assert "test_speed.py::test_new" in got, got                # never recorded: added
    assert "the box was loaded" in r.stderr.str()
    monkeypatch.setattr(PLUGIN, "_load_per_core", lambda: PLUGIN.QUIET_LOAD_PER_CORE / 2)
    run(pytester, "--record-durations").assert_outcomes(passed=3)
    assert json.loads(unit.read_text())["tests"]["test_speed.py::test_slow"] >= 0.05   # a quiet run's replace


def test_a_run_outside_a_checkout_records_nothing_unless_told_where(pytester, monkeypatch):
    """A forged leg in a test's temp dir (testing/test_triage.py) recorded its seconds into the box's
    durations dir, as a unit named after the temp dir. With no units.toml there is no unit: nothing is
    recorded unless RSI_DURATIONS_DIR says where."""
    pytester.makepyfile(test_speed=SPEED)
    monkeypatch.delenv("RSI_DURATIONS_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(pytester.path / "cache"))
    r = run(pytester, "--record-durations")
    r.assert_outcomes(passed=3)
    assert r.ret == 0 and "not recorded: no units.toml" in r.stderr.str()
    assert not (pytester.path / "cache").exists()
    (pytester.path / "units.toml").write_text('[[unit]]\nname = "u"\npath = "."\n')
    run(pytester, "--record-durations").assert_outcomes(passed=3)
    assert set(json.loads((pytester.path / "cache/rsi-tier/durations/u.json").read_text())["tests"]) == {
        "test_speed.py::test_quick", "test_speed.py::test_slow", "test_speed.py::test_new"}



def test_an_imperative_xfail_under_an_inactive_marker_is_a_skip(pytester):
    """xfail(False, ...) declares nothing: pytest.xfail() under it is a skip,
    which a tier run fails; under an active marker it is a carried known red."""
    pytester.makepyfile(
        "import pytest\n"
        "@pytest.mark.xfail(False, strict=True, reason='KI-15: not here')\n"
        "def test_inactive(): pytest.xfail('KI-15: now')\n"
        "@pytest.mark.xfail(True, strict=True, reason='KI-15: here')\n"
        "def test_active(): pytest.xfail('KI-15: now')\n")
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(failed=1, xfailed=1)
    r.stdout.fnmatch_lines(["*test_inactive*"])



def test_an_xfail_mark_added_while_the_test_runs_is_held_to_the_rules(pytester):
    pytester.makepyfile(
        "import pytest\n"
        "def test_dyn(request):\n"
        "    request.node.add_marker(pytest.mark.xfail(reason='untracked issue'))\n"
        "    assert 0, 'planted'\n")
    r = run(pytester, "--tier", "cpu")
    r.assert_outcomes(failed=1)
    r.stdout.fnmatch_lines(["*xfail without strict=True*"])


def test_a_numbered_dir_that_cannot_be_made_says_why(tmp_path):
    """pytest's make_numbered_dir swallows every mkdir error and re-words it as
    "could not create numbered dir ... after 10 tries": an ENOSPC (inodes) read
    as a vanished dir.  The plugin re-raises it with the real errno.  Run in a
    process of its own: the plugin patches pytest's module.  POSITIVE CONTROL:
    a dir that takes the mkdir makes its numbered dir as before."""
    if os.getuid() == 0:
        pytest.skip("root can write a read-only dir: the mkdir would not fail")
    code = """
import os, sys, stat
sys.path.insert(0, {tdir!r})
import rsi_pytest
from _pytest import pathlib as pl
from pathlib import Path
class Cfg:
    stash = {{}}
    def addinivalue_line(self, *a): pass
    def getoption(self, n, default=None): return None
rsi_pytest.pytest_configure(Cfg())
root = Path({root!r})
ok = pl.make_numbered_dir(root, "good-")
assert ok.is_dir(), ok
ro = root / "ro"; ro.mkdir(); ro.chmod(0o500)
from _pytest import tmpdir as td
for mk in (pl.make_numbered_dir, td.make_numbered_dir):     # tmpdir imported it by name
    try:
        mk(ro, "x-")
    except OSError as e:
        print("MSG", e.errno, e)
    else:
        print("NO ERROR")
"""
    out = subprocess.run([sys.executable, "-c", code.format(tdir=str(Path(__file__).parent), root=str(tmp_path))],
                         capture_output=True, text=True, timeout=60)
    msg = [l for l in out.stdout.splitlines() if l.startswith("MSG")]
    assert len(msg) == 2, (out.stdout, out.stderr)       # pathlib's and tmpdir's references
    for m in msg:
        assert "could not create numbered dir" in m and "Permission denied" in m and "df -i" in m, msg


def test_a_test_never_sees_the_ambient_modal_environment(pytester, monkeypatch):
    """A patch that misses would let a test run the real app.deploy with MODAL_ENVIRONMENT unset or main. Every test sees MODAL_ENVIRONMENT=kg-pytest-null,
    an environment that does not exist, so a leaked call fails there; the run's own value is back after."""
    monkeypatch.setenv("MODAL_ENVIRONMENT", "main")
    pytester.makepyfile("import os\ndef test_a(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n"
                        "def test_b(monkeypatch):\n    monkeypatch.setenv('MODAL_ENVIRONMENT', 'kg-x')\n"
                        "    assert os.environ['MODAL_ENVIRONMENT'] == 'kg-x'\n")
    run(pytester).assert_outcomes(passed=2)
    import os
    assert os.environ["MODAL_ENVIRONMENT"] == "main"


def test_a_modal_live_test_keeps_the_environment_it_was_started_with(pytester, monkeypatch):
    """POSITIVE CONTROL: the marker is the only way out, and it is a registered marker."""
    monkeypatch.setenv("MODAL_ENVIRONMENT", "kg-live-check")
    pytester.makepyfile("import os, pytest\n@pytest.mark.modal_live\n"
                        "def test_live(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-live-check'\n"
                        "def test_not_live(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n")
    run(pytester, "--strict-markers").assert_outcomes(passed=2)


def test_with_no_environment_set_a_test_still_gets_the_null_one(pytester, monkeypatch):
    monkeypatch.delenv("MODAL_ENVIRONMENT", raising=False)
    pytester.makepyfile("import os\ndef test_a(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n")
    run(pytester).assert_outcomes(passed=1)
    import os
    assert "MODAL_ENVIRONMENT" not in os.environ


def test_modal_app_deploy_raises_in_every_unit_unless_the_test_is_modal_live(pytester):
    """The deploy net is the plugin's, so every unit's tier run has it (a patch that missed once let a
    test deploy to main). modal is imported by the test file, as the Modal test files do at collection."""
    pytest.importorskip("modal")
    pytester.makepyfile("import pytest, modal\n"
                        "def test_blocked():\n    with pytest.raises(AssertionError, match='real modal App.deploy'):\n"
                        "        modal.App('never').deploy()\n"
                        "def test_own_patch_wins(monkeypatch):\n    seen = []\n"
                        "    app = modal.App('never')\n    monkeypatch.setattr(app, 'deploy', lambda *a, **k: seen.append(1))\n"
                        "    app.deploy()\n    assert seen == [1]\n"
                        "@pytest.mark.modal_live\ndef test_live_is_not_blocked():\n"
                        "    assert 'refuse' not in repr(modal.App.deploy)\n")
    run(pytester, "--strict-markers").assert_outcomes(passed=3)


def test_the_nets_survive_a_tests_own_monkeypatch_undo(pytester, monkeypatch):
    """Several tests call monkeypatch.undo(); the nets shared that object and went with it."""
    pytest.importorskip("modal")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "main")
    pytester.makepyfile("import os, pytest, modal\n"
                        "def test_a(monkeypatch):\n    monkeypatch.setenv('X', '1')\n    monkeypatch.undo()\n"
                        "    assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n"
                        "    with pytest.raises(AssertionError, match='real modal App.deploy'):\n"
                        "        modal.App('never').deploy()\n")
    run(pytester).assert_outcomes(passed=1)


def test_collection_and_session_fixtures_are_netted_too(pytester, monkeypatch):
    """A deploy at collection or in a session fixture ran before any per-test fixture."""
    pytest.importorskip("modal")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "main")
    pytester.makepyfile("import os, pytest, modal\n"
                        "seen = {}\n"
                        "try:\n    modal.App('collection').deploy()\nexcept AssertionError as e:\n    seen['collection'] = str(e)\n"
                        "seen['env_at_collection'] = os.environ['MODAL_ENVIRONMENT']\n"
                        "@pytest.fixture(scope='session', autouse=True)\ndef session_scope():\n"
                        "    try:\n        modal.App('session').deploy()\n    except AssertionError as e:\n"
                        "        seen['session'] = str(e)\n    yield\n"
                        "def test_body():\n    assert 'real modal App.deploy' in seen['collection']\n"
                        "    assert 'real modal App.deploy' in seen['session']\n"
                        "    assert seen['env_at_collection'] == 'kg-pytest-null'\n")
    run(pytester).assert_outcomes(passed=1)


def test_a_modal_live_test_gets_the_real_deploy_back_and_the_net_returns_after_it(pytester, monkeypatch):
    pytest.importorskip("modal")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "kg-live-check")
    pytester.makepyfile("import os, pytest, modal\n"
                        "@pytest.mark.modal_live\ndef test_live():\n"
                        "    assert os.environ['MODAL_ENVIRONMENT'] == 'kg-live-check'\n"
                        "    assert modal.App.deploy.__name__ != '_refuse_real_deploy'\n"
                        "def test_after():\n    assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n"
                        "    with pytest.raises(AssertionError, match='real modal App.deploy'):\n"
                        "        modal.App('never').deploy()\n")
    run(pytester, "-p", "no:randomly").assert_outcomes(passed=2)


def _workers_by_test(pytester, monkeypatch, *files, n=3):
    """Run forged files under xdist (--dist loadgroup, the legs' scheduling) with the plugin: {nodeid: worker}."""
    import json
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    out = pytester.path / "workers.jsonl"
    for name, body in files:
        pytester.makepyfile(**{name: body.replace("OUT", repr(str(out)))})
    r = pytester.runpytest_subprocess("-p", "rsi_pytest", "-p", "no:cacheprovider", "-n", str(n),
                                      "--dist", "loadgroup", "-q")
    assert r.ret == 0, r.stdout.str()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    return {row["id"]: row["worker"] for row in rows}


_RECORD = ("import os, json, time\n"
           "def _rec(i):\n    time.sleep(0.4)\n"
           "    open(OUT, 'a').write(json.dumps({'id': i, 'worker': os.environ['PYTEST_XDIST_WORKER']}) + '\\n')\n")


def test_a_file_stays_on_one_worker_and_a_spread_file_does_not(pytester, monkeypatch):
    """The legs' scheduling: loadgroup with one group per file (what loadfile did) except xdist_spread tests."""
    pytest.importorskip("xdist")
    tests = "".join(f"def test_t{i}():\n    _rec('{{N}}{i}')\n" for i in range(6))
    together = _RECORD + tests.replace("{N}", "t")
    spread = _RECORD + "import pytest\npytestmark = pytest.mark.xdist_spread\n" + tests.replace("{N}", "s")
    got = _workers_by_test(pytester, monkeypatch, ("test_together", together), ("test_spread", spread))
    assert len({w for i, w in got.items() if i.startswith("t")}) == 1, got            # one file, one worker
    assert len({w for i, w in got.items() if i.startswith("s")}) >= 2, got            # spread over idle workers


def test_a_single_test_can_opt_out_of_its_file(pytester, monkeypatch):
    pytest.importorskip("xdist")
    body = (_RECORD + "import pytest\n"
            + "".join(f"def test_k{i}():\n    _rec('k{i}')\n" for i in range(3))
            + "".join(f"@pytest.mark.xdist_spread\ndef test_x{i}():\n    _rec('x{i}')\n" for i in range(4)))
    got = _workers_by_test(pytester, monkeypatch, ("test_mixed", body))
    assert len({w for i, w in got.items() if i.startswith("k")}) == 1, got            # the unmarked ones stay together
    assert len({w for i, w in got.items()}) >= 2, got                                 # the marked ones moved


def test_the_loadgroup_suffix_is_not_part_of_a_tests_identity():
    """xdist reports a grouped test as <nodeid>@<group>; recorded durations kept the suffix and --slow
    filtered on the bare id, so grouped slow tests vanished from it. The key is the test's own id."""
    strip = PLUGIN.strip_group_suffix
    assert strip("tests/test_a.py::test_x[0]@tests/test_a.py") == "tests/test_a.py::test_x[0]"
    assert strip("tests/test_a.py::test_x@tests/test_a.py") == "tests/test_a.py::test_x"
    assert strip("tests/test_a.py::test_x[a@b.py]") == "tests/test_a.py::test_x[a@b.py]"      # an id's own @
    assert strip("tests/test_a.py::test_x[0]") == "tests/test_a.py::test_x[0]"
    # a test's own xdist_group names its group; two groups are joined with "_"
    assert strip("tests/test_a.py::test_x@sm_100a-sched") == "tests/test_a.py::test_x"
    assert strip("tests/test_a.py::C::test_x[0]@bundle_sm_100a") == "tests/test_a.py::C::test_x[0]"
    assert strip("tests/test_a.py::test_x[a@b]@one_tests/test_b.py") == "tests/test_a.py::test_x[a@b]"
    rec = PLUGIN._recorded_tests({"tests": {"a.py::t[0]@a.py": 5.0, "a.py::t[0]": 3.0, "b.py::u": 1.0}})
    assert rec == {"a.py::t[0]": 5.0, "b.py::u": 1.0}              # one test, one entry (the larger)


def test_a_named_group_records_its_tests_under_their_own_ids(pytester, monkeypatch):
    """A test that names its own xdist_group (to share one setup with other files) reports as
    <nodeid>@<name>, and its durations must record under the plain id that --fast, --slow and the reruns use."""
    pytest.importorskip("xdist")
    pytester.makepyfile(test_named="import pytest\n"
                        "@pytest.mark.xdist_group('shared-setup')\ndef test_one(): pass\n"
                        "@pytest.mark.xdist_group('shared-setup')\n@pytest.mark.xdist_group('sm_100a')\n"
                        "def test_two(): pass\n"
                        "def test_plain(): pass\n")
    d = _durations(pytester, monkeypatch, {})
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PLUGIN_PATH.parent), os.environ.get("PYTHONPATH", "")]))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2",
                                      "--dist", "loadgroup", "--tier", "cpu", "--record-durations")
    r.assert_outcomes(passed=3)
    got = json.loads((d / f"{pytester.path.name}.json").read_text())["tests"]
    assert set(got) == {"test_named.py::test_one", "test_named.py::test_two", "test_named.py::test_plain"}, got


def test_a_group_name_the_runner_cannot_strip_is_refused(pytester, monkeypatch):
    """A colon, bracket or @ in an xdist_group name stays in the reported id (or cuts it short), so its tests
    would record and rerun under ids that name no test: the plugin refuses the run and names the test."""
    pytester.makepyfile(test_bad="import pytest\n@pytest.mark.xdist_group('sched:sm_100a')\ndef test_one(): pass\n")
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "--tier", "cpu")
    assert r.ret != 0
    assert "test_bad.py::test_one: xdist_group name 'sched:sm_100a'" in r.stderr.str() + r.stdout.str()


def test_loadgroup_hands_out_the_longest_recorded_unit_first(pytester, monkeypatch):
    """xdist orders loadgroup's work units by test count, so a slow file of few tests started last and set the
    leg's end (kbm02, 198 s, started 379 s into the 630 s kernelbox leg). The plugin's scheduler hands the units
    out longest first by recorded seconds: one worker runs them in that order."""
    pytest.importorskip("xdist")
    order = pytester.path / "order.txt"
    rec = f"def _rec(name):\n    open({str(order)!r}, 'a').write(name + '\\n')\n"
    pytester.makepyfile(test_many=rec + "".join(f"def test_m{i}():\n    _rec('many')\n" for i in range(6)),
                        test_few=rec + "def test_f():\n    _rec('few')\n")
    _durations(pytester, monkeypatch, {"test_few.py::test_f": 90.0,
                                      **{f"test_many.py::test_m{i}": 0.5 for i in range(6)}})
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "1",
                                      "--dist", "loadgroup")
    assert r.ret == 0, r.stdout.str()
    assert order.read_text().split() == ["few"] + ["many"] * 6, order.read_text()
    # tier.py --since: the file its reach.json names goes first, however short (keys as the plugin's own)
    order.unlink()
    (pytester.path / "reach.json").write_text(json.dumps({"files": {"test_many.py": 2}}))
    monkeypatch.setenv("RSI_REACH_FILE", str(pytester.path / "reach.json"))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "1",
                                      "--dist", "loadgroup")
    assert r.ret == 0, r.stdout.str()
    assert order.read_text().split() == ["many"] * 6 + ["few"], order.read_text()


def test_a_dead_worker_leaves_no_test_unrun_and_no_hang(pytester, monkeypatch):
    """A worker runs a test only once it holds the next one, or its shutdown, and xdist hands a dead worker's
    replacement one unit: given a unit of one test, it waited forever with work still queued (batch 0725a's
    kernelscope leg, 35 tests never ran, ended by the stall kill). One worker makes the order certain: a's
    three tests, then z's first; z's second kills the worker, which leaves z's second and b to its
    replacement. Every test runs, and the run ends."""
    pytest.importorskip("xdist")
    pytester.makepyfile(test_a="import pytest\n@pytest.mark.parametrize('i', range(3))\ndef test_x(i):\n    pass\n",
                        test_z="import os\nS = os.path.join(os.path.dirname(__file__), 'died')\n"
                               "def test_first():\n    pass\n"
                               "def test_dies_once():\n    if not os.path.exists(S):\n"
                               "        open(S, 'w').close()\n        os._exit(1)\n",
                        test_b="def test_last():\n    pass\n")
    _durations(pytester, monkeypatch, {})        # handed out by test count: a, z, b
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "1",
                                      "--dist", "loadgroup", "-rA", timeout=60)
    out = r.stdout.str()
    assert "crashed while running 'test_z.py::test_dies_once" in out, out
    ran = {line.split()[1].split("@")[0] for line in out.splitlines() if line.startswith("PASSED ")}
    assert ran == {*(f"test_a.py::test_x[{i}]" for i in range(3)), "test_z.py::test_first",
                   "test_z.py::test_dies_once", "test_b.py::test_last"}, out


def test_a_worker_that_dies_after_its_tests_fails_the_run_and_says_so(pytester, monkeypatch):
    """An xdist worker that exited 7 in its session's cleanup, after its tests had
    passed, left the run green, with rc 0 and nothing in the progress file. The controller now writes a ``W`` line
    for a worker that went down before it ended its session, at once, and fails the run."""
    pytest.importorskip("xdist")
    pytester.makepyfile(test_a="def test_a():\n    pass\n")
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    progress = pytester.path / "leg.progress"
    monkeypatch.setenv("RSI_PROGRESS_FILE", str(progress))
    monkeypatch.delenv("RSI_PROGRESS_OWNER", raising=False)
    # under an outer xdist run this process is a worker: its id would make the inner controller exit 7 too
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    args = ("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "1", "--max-worker-restart", "1")
    r = pytester.runpytest_subprocess(*args, timeout=60)
    assert r.ret == 0 and "W\t" not in progress.read_text(), r.stdout.str()       # the control
    pytester.makeconftest("import os, pytest\n@pytest.hookimpl(trylast=True)\n"
                          "def pytest_sessionfinish(session, exitstatus):\n"
                          "    if os.environ.get('PYTEST_XDIST_WORKER'):\n        os._exit(7)\n")
    r = pytester.runpytest_subprocess(*args, timeout=60)
    out = r.stdout.str() + r.stderr.str()
    assert r.ret == pytest.ExitCode.TESTS_FAILED, out
    assert "[rsi worker down]" in out and "went down before ending their session: gw0 (Not properly terminated)" in out, out
    assert "W\tgw0\tNot properly terminated" in progress.read_text(), progress.read_text()


def test_a_worker_that_dies_in_a_run_the_filters_emptied_fails_it_too(pytester, monkeypatch):
    """Every test deselected by --tier is exit 5, which the plugin left alone, and the
    surviving worker's filter record let the tier read the leg as empty and green although gw0 exited 7."""
    pytest.importorskip("xdist")
    pytester.makepyfile(test_a="import pytest\n@pytest.mark.gpu\ndef test_a():\n    pass\n"
                               "@pytest.mark.gpu\ndef test_b():\n    pass\n")
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    monkeypatch.setenv("RSI_PROGRESS_FILE", str(pytester.path / "leg.progress"))
    monkeypatch.delenv("RSI_PROGRESS_OWNER", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)    # the outer worker's id is not the inner gw0's
    args = ("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-n", "2", "--max-worker-restart", "0", "--tier", "cpu")
    r = pytester.runpytest_subprocess(*args, timeout=60)
    assert r.ret == pytest.ExitCode.NO_TESTS_COLLECTED, r.stdout.str()       # the control: an empty run is exit 5
    pytester.makeconftest("import os, pytest\n@pytest.hookimpl(trylast=True)\n"
                          "def pytest_sessionfinish(session, exitstatus):\n"
                          "    if os.environ.get('PYTEST_XDIST_WORKER') == 'gw0':\n        os._exit(7)\n")
    r = pytester.runpytest_subprocess(*args, timeout=60)
    out = r.stdout.str() + r.stderr.str()
    assert r.ret == pytest.ExitCode.TESTS_FAILED and "[rsi worker down]" in out, out


def test_longest_first_counts_an_unrecorded_test_at_the_recorded_mean():
    units = {"many.py": [f"many.py::t{i}" for i in range(4)], "slow.py": ["slow.py::t"],
             "new.py": ["new.py::a", "new.py::b"]}
    recorded = {**{f"many.py::t{i}": 0.5 for i in range(4)}, "slow.py::t": 10.0}
    # many 2.0 s, slow 10.0 s, new unrecorded: 2 x the mean 2.4 s = 4.8 s
    assert PLUGIN.longest_first(units, recorded) == ["slow.py", "new.py", "many.py"]
    # nothing recorded: xdist's own order, by test count
    assert PLUGIN.longest_first(units, {}) == ["many.py", "new.py", "slow.py"]
    # a tie keeps the given order
    assert PLUGIN.longest_first({"x": ["x::a"], "y": ["y::a"]}, {}) == ["x", "y"]


# A child's own `--env main` wins over the null environment it inherits, and `--env main` is how
# production is deployed (rsi_core.deploy_guard): the net refuses such a child before it starts.

def _modal_cli(dir_path, real=True):
    """A `modal` in ``dir_path``: one the net takes for the real CLI (it starts modal.__main__, as pip's
    script does) or a plain stand-in; either only leaves a mark (``ran``) when run."""
    dir_path.mkdir(parents=True, exist_ok=True)
    cli = dir_path / "modal"
    body = "# stand-in for: from modal.__main__ import main\n" if real else "# a stand-in\n"
    cli.write_text(f"#!/bin/sh\n{body}touch {dir_path / 'ran'}\n")
    cli.chmod(0o755)
    return str(dir_path)


@pytest.mark.parametrize("cmd", [
    [sys.executable, "-m", "modal", "deploy", "app.py"],
    "modal deploy -e main app.py",
    "modal --profile default deploy app.py",                  # a root option first
    "modal --profile run deploy app.py",                      # an option's value is not the command
    "modal deploy --tag -emain app.py",
    [sys.executable, "-m", "kernelbox.deploy"],               # its default command is deploy
    [sys.executable, "-m", "kernelbox.deploy", "--env", "main"],
    [sys.executable, "-m", "kernelbox.deploy", "deploy-gpu", "--env", "x"],    # the GPU app's child
    "cd studio/kernelbox && PYTHONPATH=python:../kerneltools/python py -m kernelbox.deploy deploy --env main",
    [sys.executable, "studio/cloud/deploy.py", "--app", "x", "deploy"],
    ["bash", "-c", "python -m kernelbox.deploy deploy --env main"],        # a shell's script
    ["bash", "-c", "true;modal deploy -e main -m kernelbox.mcp.modal"],     # no spaces round ;
    ["bash", "-c", "true\nmodal deploy app.py"],                            # a newline
    ["timeout", "60", "modal", "deploy", "-e", "main", "app.py"],           # wrappers
    "env -u MODAL_ENVIRONMENT modal deploy app.py",
    "uv run modal deploy app.py",
])
def test_a_child_that_would_deploy_is_named(cmd, tmp_path):
    assert PLUGIN.deploy_command(cmd, _modal_cli(tmp_path / "bin"))


@pytest.mark.parametrize("cmd", [
    [sys.executable, "-c", "pass"],
    "modal app list",
    "modal run deploy.py",
    "modal --profile deploy run app.py",
    "smoke.py run --boundary modal --phase deploy",           # `modal` as an option's value
    [sys.executable, "-m", "kernelbox.deploy", "endpoint"],
    [sys.executable, "-m", "kernelbox.deploy", "--help"],
    [sys.executable, "studio/cloud/deploy.py", "urls", "--env", "main"],
    [sys.executable, "fake_modal.py", "db", "deploy", "probe"],              # scripts' fake CLI
])
def test_other_children_are_not(cmd, tmp_path):
    assert PLUGIN.deploy_command(cmd, _modal_cli(tmp_path / "bin")) is None


def test_a_modal_that_is_not_the_real_cli_is_not_a_deploy(tmp_path):
    """The resolved program counts, not its name: a tmp-path stand-in, or a `modal` the child cannot find."""
    fake = _modal_cli(tmp_path / "fake", real=False)
    assert PLUGIN.deploy_command("modal deploy app.py", fake) is None
    assert PLUGIN.deploy_command([f"{fake}/modal", "deploy", "app.py"], fake) is None
    assert PLUGIN.deploy_command("modal deploy app.py", str(tmp_path / "nothing")) is None
    real = _modal_cli(tmp_path / "real")
    assert PLUGIN.deploy_command([f"{real}/modal", "deploy", "app.py"], fake)          # by its path


def test_the_childs_own_program_path_and_cwd_count(tmp_path):
    """Popen's executable= (positional too), the child's PATH (bytes keys, relative entries
    from its cwd) and an env without PATH (the default search path) decide what the child runs."""
    real = _modal_cli(tmp_path / "child" / "bin")
    probe = object.__new__(subprocess.Popen)                  # refused before anything starts

    def refused(*a, **k):
        try:
            PLUGIN._refusing_popen_init(probe, *a, **k)
        except AssertionError as exc:
            return "child process that would deploy" in str(exc)
        raise AssertionError("not refused, and it would have started")
    deploy = ["alias", "deploy", "-e", "main", "x.py"]
    assert refused(deploy, executable=f"{real}/modal")
    assert refused(deploy, -1, f"{real}/modal")                                    # bufsize, executable
    assert refused(["modal", "deploy", "x.py"], cwd=tmp_path / "child", env={"PATH": "bin"})
    assert refused(["modal", "deploy", "x.py"], env={b"PATH": os.fsencode(real)})
    assert PLUGIN.deploy_command(["modal", "deploy", "x.py"], os.get_exec_path({})) is None   # defpath


def test_a_child_that_would_deploy_never_starts_and_others_do(pytester, monkeypatch, tmp_path):
    """Red-first control in a run: `bash -c` and `timeout 60 modal deploy` children are refused before
    they start (the CLI never leaves its mark); other children, and the same CLI's other commands, run."""
    cli = _modal_cli(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{cli}{os.pathsep}{os.environ.get('PATH', '')}")
    pytester.makepyfile("import subprocess, sys, pytest\n"
                        "@pytest.mark.parametrize('cmd', [['bash', '-c', 'true; modal deploy -e main x.py'],\n"
                        "                                 ['timeout', '60', 'modal', 'deploy', '-e', 'main', 'x.py']])\n"
                        "def test_refused(cmd):\n"
                        "    with pytest.raises(AssertionError, match='child process that would deploy'):\n"
                        "        subprocess.run(cmd)\n"
                        "def test_others_run():\n"
                        "    assert subprocess.run([sys.executable, '-c', 'pass']).returncode == 0\n")
    run(pytester).assert_outcomes(passed=3)
    assert not (tmp_path / "bin" / "ran").exists()
    assert subprocess.run(["modal", "app", "list"]).returncode == 0 and (tmp_path / "bin" / "ran").exists()


def test_modal_live_lifts_the_child_refusal(pytester, tmp_path):
    """POSITIVE CONTROL, in a child pytest (this run's own net would refuse in-process): a modal_live test
    starts the deploy; the next test is netted again."""
    cli = _modal_cli(tmp_path / "bin")
    pytester.makepyfile("import subprocess, pytest\n"
                        "@pytest.mark.modal_live\n"
                        "def test_live():\n"
                        "    assert subprocess.run(['bash', '-c', 'modal deploy -e main x.py']).returncode == 0\n"
                        "def test_after():\n"
                        "    with pytest.raises(AssertionError, match='child process that would deploy'):\n"
                        "        subprocess.run(['bash', '-c', 'modal deploy -e main x.py'])\n")
    env = {"PATH": f"{cli}{os.pathsep}{os.environ.get('PATH', '')}",
           "PYTHONPATH": f"{PLUGIN_PATH.parent}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider",
                        "-p", "no:randomly", "-q", str(pytester.path)], cwd=pytester.path,
                       env={**os.environ, **env}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "2 passed" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "bin" / "ran").exists()


def test_modal_runner_deploys_are_refused_too(pytester):
    """App.deploy's implementation (modal.runner._deploy_app) and the CLI's binding of deploy_app: a call
    that goes round App.deploy (a CLI test, an explicit environment_name) is refused as well; the plugin
    patches them only once modal itself imported them."""
    pytest.importorskip("modal")
    pytester.makepyfile("import asyncio, pytest, modal, modal.runner, modal.cli.run\n"
                        "def test_runner():\n    app = modal.App('never')\n"
                        "    for f in (modal.runner.deploy_app, modal.cli.run.deploy_app):\n"
                        "        with pytest.raises(AssertionError, match='modal.runner.deploy_app'):\n"
                        "            f(app, environment_name='main')\n"
                        "    with pytest.raises(AssertionError, match='modal.runner.deploy_app'):\n"
                        "        asyncio.run(modal.runner._deploy_app(app, environment_name='main'))\n")
    run(pytester).assert_outcomes(passed=1)


_PLAIN_CONFTEST = ("import sys\nsys.path.insert(0, %r)\nimport rsi_pytest\n"
                   "def pytest_configure(config):\n    rsi_pytest.ensure_modal_net(config)\n")
_PLAIN_TEST = ("import os, pytest\n"
               "def test_env(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n"
               "def test_undo_cannot_lift_it(monkeypatch):\n    monkeypatch.undo()\n"
               "    assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n"
               "@pytest.mark.modal_live\ndef test_live():\n    assert os.environ['MODAL_ENVIRONMENT'] == 'kg-live-check'\n"
               "def test_child_deploy_refused():\n    import subprocess\n"
               "    with pytest.raises(AssertionError):\n        subprocess.Popen(['modal', 'deploy', '-e', 'main', 'x.py'])\n")


def test_a_bare_pytest_gets_the_modal_nets_from_the_units_conftest(pytester, monkeypatch):
    """A bare pytest (no -p rsi_pytest) reached Modal's real runner.deploy_app: the null
    environment and the deploy refusals were the plugin's alone. A unit's conftest now registers the nets."""
    monkeypatch.setenv("MODAL_ENVIRONMENT", "kg-live-check")
    pytester.makeconftest(_PLAIN_CONFTEST % str(PLUGIN_PATH.parent))
    pytester.makepyfile(_PLAIN_TEST)
    r = pytester.runpytest_subprocess("-p", "no:cacheprovider", "--strict-markers")
    r.assert_outcomes(passed=4)


def test_the_nets_are_not_registered_twice_when_the_tier_plugin_is_loaded(pytester, monkeypatch):
    monkeypatch.setenv("MODAL_ENVIRONMENT", "main")
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    pytester.makeconftest(_PLAIN_CONFTEST % str(PLUGIN_PATH.parent))
    pytester.makepyfile("import os\ndef test_once(request):\n"
                        "    assert not request.config.pluginmanager.hasplugin('rsi_modal_net_only')\n"
                        "    assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n")
    pytester.runpytest_subprocess("-p", "rsi_pytest", "-p", "no:cacheprovider").assert_outcomes(passed=1)


_LIVE_TESTS = ("import os, pytest\n"
               "@pytest.mark.modal_live\ndef test_live():\n    assert os.environ['MODAL_ENVIRONMENT'] == 'kg-live-check'\n"
               "def test_a(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n"
               "def test_b(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n"
               "def test_c(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n")


@pytest.mark.parametrize("how", ["bare", "tier"])
def test_a_modal_live_test_under_xdist_gets_the_environment_the_session_started_with(pytester, monkeypatch, how):
    """The controller nulls MODAL_ENVIRONMENT before its workers start, so a worker saved the null value as
    'the original' and a modal_live test got kg-pytest-null. The original travels in RSI_ORIG_MODAL_ENVIRONMENT."""
    pytest.importorskip("xdist")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "kg-live-check")
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    pytester.makeconftest(_PLAIN_CONFTEST % str(PLUGIN_PATH.parent))
    pytester.makepyfile(_LIVE_TESTS)
    args = ["-p", "rsi_pytest"] if how == "tier" else []
    r = pytester.runpytest_subprocess(*args, "-p", "no:cacheprovider", "-n", "2", "--dist", "loadgroup")
    r.assert_outcomes(passed=4)


def test_the_orig_env_marker_is_removed_with_the_session_and_an_unset_start_stays_unset(pytester, monkeypatch):
    monkeypatch.delenv("MODAL_ENVIRONMENT", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    pytester.makeconftest(_PLAIN_CONFTEST % str(PLUGIN_PATH.parent))
    pytester.makepyfile("import os, pytest\n"
                        "@pytest.mark.modal_live\ndef test_live(): assert 'MODAL_ENVIRONMENT' not in os.environ\n"
                        "def test_null(): assert os.environ['MODAL_ENVIRONMENT'] == 'kg-pytest-null'\n"
                        "def test_marker_present(): assert 'RSI_ORIG_MODAL_ENVIRONMENT' in os.environ\n")
    pytester.runpytest_subprocess("-p", "no:cacheprovider").assert_outcomes(passed=3)


def test_a_tier_plugin_loaded_by_a_qualified_name_is_not_doubled_by_the_conftest():
    import types
    pm = pytest.PytestPluginManager()
    qualified = types.ModuleType("somepkg.rsi_pytest")
    pm.register(qualified, "somepkg.rsi_pytest")
    PLUGIN.ensure_modal_net(types.SimpleNamespace(pluginmanager=pm))
    assert not pm.hasplugin("rsi_modal_net_only")
    bare = pytest.PytestPluginManager()
    PLUGIN.ensure_modal_net(types.SimpleNamespace(pluginmanager=bare))
    assert bare.hasplugin("rsi_modal_net_only")


def test_a_session_nested_in_a_netted_one_starts_from_its_own_environment(pytester, monkeypatch):
    """The tier run's own pytester sessions (and any pytest a test starts) inherit the outer session's
    RSI_ORIG_MODAL_ENVIRONMENT. The marker is only trusted by a process whose MODAL_ENVIRONMENT is the null one
    (a worker of a netted controller); a process with its own value starts from that, and puts the outer marker
    back when it ends."""
    monkeypatch.setenv("RSI_ORIG_MODAL_ENVIRONMENT", "unset")                 # the outer session's, stale here
    monkeypatch.setenv("MODAL_ENVIRONMENT", "kg-live-check")                    # this inner session's own
    pytester.makeconftest(_PLAIN_CONFTEST % str(PLUGIN_PATH.parent))
    pytester.makepyfile(_LIVE_TESTS + "def test_marker_is_ours():\n"
                        "    assert os.environ['RSI_ORIG_MODAL_ENVIRONMENT'] == 'set:kg-live-check'\n")
    pytester.runpytest_subprocess("-p", "no:cacheprovider").assert_outcomes(passed=5)
    assert os.environ["RSI_ORIG_MODAL_ENVIRONMENT"] == "unset"                  # not removed from under the outer one


_RETENTION = ("def test_passes(tmp_path):\n    (tmp_path / 'f').write_text('x')\n"
              "def test_fails(tmp_path):\n    (tmp_path / 'f').write_text('x')\n    assert False\n")


def _kept_tmp_dirs(pytester, monkeypatch, *args, ini=None):
    """Run a passing and a failing test that each use tmp_path, under the plugin; the names of the test dirs left
    behind in the run's basetemp (pytester gives each run its own: runpytest-<n>)."""
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    pytester.makepyfile(test_retention=_RETENTION)
    if ini:
        pytester.makeini(ini)
    before = {p for p in pytester.path.glob("runpytest-*") if p.is_dir() and not p.is_symlink()}
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-q", *args)
    assert r.ret == 1, r.stdout.str()                      # the failing test fails, nothing else does
    new = {p for p in pytester.path.glob("runpytest-*") if p.is_dir() and not p.is_symlink()} - before
    assert len(new) == 1, new
    (base,) = new
    return sorted(p.name for p in base.glob("test_*")                              # not the *current links, not the
                  if not p.is_symlink() and any(p.iterdir()))                      # empty marker of a deleted dir


def test_a_passing_tests_tmp_path_is_deleted_but_a_failed_ones_stays_for_triage(pytester, monkeypatch):
    """pytest keeps every numbered run dir for 3 days, whole: on a busy machine 47 of them held 172k of /tmp's inodes (one run
    52k). With the plugin only the failing test's dir stays (rerun-alone and triage read what it left)."""
    assert _kept_tmp_dirs(pytester, monkeypatch) == ["test_fails0"]


def test_the_caller_can_keep_every_tmp_path(pytester, monkeypatch):
    assert _kept_tmp_dirs(pytester, monkeypatch, "-o", "tmp_path_retention_policy=all") == ["test_fails0",
                                                                                          "test_passes0"]
    assert _kept_tmp_dirs(pytester, monkeypatch, ini="[pytest]\ntmp_path_retention_policy = all\n") == [
        "test_fails0", "test_passes0"]


def test_the_default_survives_strict_warnings_and_an_earlier_read_of_the_policy(pytester, monkeypatch):
    """-W error must not abort the run over pytest 9's inicfg deprecation; a conftest that read the policy first (so
    pytest cached the default, "all") does not defeat the plugin's default."""
    pytester.makeconftest("import pytest\n@pytest.hookimpl(tryfirst=True)\n"
                          "def pytest_configure(config):\n    config.getini('tmp_path_retention_policy')\n")
    assert _kept_tmp_dirs(pytester, monkeypatch, "-W", "error") == ["test_fails0"]


def test_the_retention_delete_runs_after_the_tests_monkeypatches_are_undone(pytester, monkeypatch):
    """c17 gate: kernelbox test_result_spill patches os.open to fail ("body read before size refusal") and asks for
    tmp_path after monkeypatch; fixtures tear down in reverse, so pytest's delete of a passing test's tmp_path ran
    while the patch was still on, and shutil.rmtree's os.open failed the TEARDOWN of a passing test. The runner
    deletes after every fixture is gone, and a delete that fails never fails a test."""
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    pytester.makepyfile(test_patched=(
        "import os, pytest\n"
        "@pytest.mark.parametrize('what', ['open', 'scandir', 'rmdir', 'unlink', 'lstat'])\n"
        "def test_passes(monkeypatch, tmp_path, what):\n"
        "    (tmp_path / 'f').write_text('x')\n"
        "    def boom(*a, **k):\n        pytest.fail('patched os.' + what + ' reached the cleanup')\n"
        "    monkeypatch.setattr(os, what, boom)\n"
        "def test_fails(tmp_path):\n    (tmp_path / 'f').write_text('x')\n    assert False\n"
    ))
    before = {p for p in pytester.path.glob("runpytest-*") if p.is_dir() and not p.is_symlink()}
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-q", "-p", "no:xdist")
    r.assert_outcomes(passed=5, failed=1)                  # the five passes stay passes, no teardown error
    (base,) = {p for p in pytester.path.glob("runpytest-*") if p.is_dir() and not p.is_symlink()} - before
    assert sorted(p.name for p in base.glob("test_*") if not p.is_symlink() and any(p.iterdir())) == ["test_fails0"]


def test_a_deleted_tmp_path_name_is_not_handed_out_again(pytester, monkeypatch):
    """pytest numbers a new dir after the highest existing one, so once a passing test's dir is gone the next
    parametrize gets the SAME path back (pytest cuts the dir name at 30 characters, so params of a long test name
    share it): kernelbox's doctor memoised a probe by path and answered for the previous
    script (test_the_identity_probe_is_the_call_edits_make). The runner leaves the name behind, empty."""
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    seen = pytester.path / "seen.txt"
    pytester.makepyfile(test_names=(
        "import pytest\n@pytest.mark.parametrize('i', range(3))\n"
        f"def test_a_name_long_enough_for_pytest_to_cut_it(tmp_path, i):\n    open({str(seen)!r}, 'a').write(str(tmp_path) + '\\n')\n"
        "    (tmp_path / 'f').write_text('x')\n"))
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-q", "-p", "no:xdist")
    r.assert_outcomes(passed=3)
    paths = seen.read_text().split()
    assert len(set(paths)) == 3, paths


def _trim_state(monkeypatch, **over):
    R = PLUGIN                                  # the file under test, so a guard's mutant reaches it
    state = {"file": None, "libc": None, "controller": False, "last": 0.0}
    state.update(over)
    for k, v in state.items():
        monkeypatch.setitem(R._TRIM, k, v)
    monkeypatch.delenv("RSI_MALLOC_TRIM", raising=False)
    monkeypatch.setattr(R, "_rss_gb", lambda: 3.0)
    return R


def test_the_heap_is_trimmed_when_the_next_test_file_starts_and_only_then(monkeypatch):
    """A worker keeps what Python freed (glibc): malloc_trim(0) at each file boundary gives it back. Not per test, not
    before the first file, and RSI_MALLOC_TRIM=0 turns it off."""
    R = _trim_state(monkeypatch)
    calls = []
    monkeypatch.setattr(R, "_malloc_trim", lambda: calls.append(1))
    monkeypatch.setattr(R, "_TRIM_MIN_GAP_S", 0.0)
    for nodeid in ("a.py::t1", "a.py::t2", "a.py::t3[x]", "b.py::t1", "b.py::t2", "c.py::t1"):
        R.pytest_runtest_logstart(nodeid, ("x", 0, ""))                # the HOOK, as pytest calls it
    assert len(calls) == 2, calls                                   # a->b and b->c; not the first file, not per test
    monkeypatch.setenv("RSI_MALLOC_TRIM", "0")
    R.pytest_runtest_logstart("d.py::t1", ("x", 0, ""))
    assert len(calls) == 2, "the knob did not turn the trim off"


def test_the_trim_is_bounded_in_cost_and_never_runs_in_the_xdist_controller(monkeypatch):
    """The controller replays logstart for interleaved workers (a trim per test there), and a trim per
    boundary with no floor costs seconds on a big heap. The controller never trims; a small heap is not trimmed; two
    trims are at least _TRIM_MIN_GAP_S apart."""
    R = _trim_state(monkeypatch, controller=True)
    calls = []
    monkeypatch.setattr(R, "_malloc_trim", lambda: calls.append(1))
    for nodeid in ("a.py::t1", "b.py::t1", "a.py::t2", "b.py::t2"):
        R.pytest_runtest_logstart(nodeid, ("x", 0, ""))
    assert calls == [], "the xdist controller trimmed"
    R = _trim_state(monkeypatch)
    monkeypatch.setattr(R, "_rss_gb", lambda: 0.1)                  # a small heap
    for nodeid in ("a.py::t1", "b.py::t1", "c.py::t1"):
        R.pytest_runtest_logstart(nodeid, ("x", 0, ""))
    assert calls == [], "a heap under the floor was trimmed"
    monkeypatch.setattr(R, "_rss_gb", lambda: 3.0)
    monkeypatch.setitem(R._TRIM, "file", None)
    for nodeid in ("a.py::t1", "b.py::t1", "c.py::t1", "d.py::t1"):  # three boundaries inside one gap
        R.pytest_runtest_logstart(nodeid, ("x", 0, ""))
    assert len(calls) == 1, calls


def test_a_file_boundary_parks_all_but_the_most_recent_sass_serves(monkeypatch):
    """A worker kept a `sass serve` child, 0.5-2 GB, for every schema any earlier file used (integ's kernelscope
    worker of batch 0725a: eight, 6.8 GB). When the next file starts, every sass_client the worker loaded, under
    any module name, parks all but its _KEEP_SERVES most recently used; RSI_PARK_SERVES=0 keeps them."""
    R = _trim_state(monkeypatch)
    monkeypatch.setattr(R, "_malloc_trim", lambda: None)
    monkeypatch.setattr(R, "_TRIM_MIN_GAP_S", 0.0)
    parked = []
    for name in ("sass_client", "tools.sass_client"):
        mod = types.ModuleType(name)
        mod.park_idle = lambda keep, _n=name: parked.append((_n, keep)) or 3
        monkeypatch.setitem(sys.modules, name, mod)
    for nodeid in ("a.py::t1", "a.py::t2", "b.py::t1"):
        R.pytest_runtest_logstart(nodeid, ("x", 0, ""))
    assert sorted(parked) == [("sass_client", R._KEEP_SERVES), ("tools.sass_client", R._KEEP_SERVES)], parked
    monkeypatch.setenv("RSI_PARK_SERVES", "0")
    R.pytest_runtest_logstart("c.py::t1", ("x", 0, ""))
    assert len(parked) == 2, "the knob did not keep them"


def test_the_real_trim_runs_and_a_missing_libc_turns_it_off_quietly(monkeypatch):
    import ctypes
    R = _trim_state(monkeypatch)
    if sys.platform == "linux" and ctypes.util.find_library("c"):
        got = R._malloc_trim()
        if R._TRIM["libc"] is not False:                              # glibc: the native call ran and answered 0 or 1
            assert got in (0, 1), got
    monkeypatch.setitem(R._TRIM, "libc", None)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: (_ for _ in ()).throw(OSError("no libc")))
    assert R._malloc_trim() is None
    assert R._TRIM["libc"] is False                                   # remembered: never tried again (musl, macOS)


def test_under_xdist_only_the_workers_trim(pytester, monkeypatch):
    """The controller replays every worker's logstart; a trim there per interleaved test would stall scheduling
   . Real xdist run: the trims that happen are all workers'."""
    pytest.importorskip("xdist")
    out = pytester.path / "trims.txt"
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent))
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    # under an outer xdist run the inner controller would inherit a worker's id and pass for one
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    pytester.makeconftest(
        "import os, rsi_pytest\n"
        f"OUT = {str(out)!r}\n"
        "rsi_pytest._TRIM_MIN_GAP_S = 0.0\n"
        "rsi_pytest._TRIM_MIN_RSS_GB = 0.0\n"
        "def _fake():\n"
        "    open(OUT, 'a').write(os.environ.get('PYTEST_XDIST_WORKER', 'controller') + '\\n')\n"
        "    return 0\n"
        "rsi_pytest._malloc_trim = _fake\n")
    for n in range(6):
        pytester.makepyfile(**{f"test_f{n}": "def test_a():\n    pass\ndef test_b():\n    pass\n"})
    r = pytester.runpytest_subprocess("-p", PLUGIN_PATH.stem, "-p", "no:cacheprovider", "-q", "-n", "2",
                                      "--dist", "loadgroup")
    assert r.ret == 0, r.stdout.str()
    who = out.read_text().split() if out.exists() else []
    assert who and set(who) <= {"gw0", "gw1"}, who                  # at least one worker trimmed, never the controller


def test_a_test_serve_polls_for_shutdown_often_and_keeps_a_poll_it_is_given(monkeypatch):
    import inspect
    import socketserver
    seen = []
    monkeypatch.setattr(socketserver.BaseServer, "serve_forever", lambda self, poll_interval=0.5: seen.append(poll_interval))
    PLUGIN._install_quick_serve_poll()
    f = socketserver.BaseServer.serve_forever
    PLUGIN._install_quick_serve_poll()
    assert socketserver.BaseServer.serve_forever is f              # once: never wrapped twice
    assert inspect.signature(f).parameters["poll_interval"].default == PLUGIN.TEST_SERVE_POLL_S < 0.5
    socketserver.TCPServer.serve_forever(None)
    socketserver.TCPServer.serve_forever(None, poll_interval=0.2)
    assert seen == [PLUGIN.TEST_SERVE_POLL_S, 0.2]


# ── the signal guard (a test's killpg(1) was once kill(-1)) ────────
# Recorder-only: every check builds the guard OVER a recorder, so a regressed
# guard sends nothing real.

sys.modules.setdefault("rsi_pytest_under_test", PLUGIN)


@pytest.fixture
def guarded():
    """(guarded kill, guarded killpg, what reached the recorders)."""
    sent = []
    kill = PLUGIN._make_guard(lambda p, s: sent.append(("kill", p, s)), "kill")
    killpg = PLUGIN._make_guard(lambda g, s: sent.append(("killpg", g, s)), "killpg")
    yield kill, killpg, sent
    PLUGIN._guard_state()["refused"].clear()       # these tests asked for their refusals


@pytest.mark.parametrize("call", [("kill", 0), ("kill", -1), ("kill", 1), ("kill", -4242),
                                  ("killpg", 1), ("killpg", 0), ("killpg", "own")])
def test_the_signal_guard_refuses_groups_init_and_the_own_group(guarded, call):
    kill, killpg, sent = guarded
    kind, target = call
    target = os.getpgrp() if target == "own" else target
    with pytest.raises(PLUGIN.SignalRefusedByTestGuard):
        (kill if kind == "kill" else killpg)(target, 9)
    assert sent == []


def test_the_signal_guard_passes_real_targets_and_probes(guarded):
    kill, killpg, sent = guarded
    kill(424242, 15)
    killpg(424242, 15)
    kill(-1, 0)                                    # signal 0 sends nothing: a probe
    assert sent == [("kill", 424242, 15), ("killpg", 424242, 15), ("kill", -1, 0)]


def test_the_guard_chains_to_a_recorder_it_finds_and_wraps_os_and_posix_once(monkeypatch):
    """Re-arming swapped a session recorder for the real
    call (its fake pids then reached the kernel). The guard wraps what it finds."""
    import posix
    sent = []
    rec = lambda p, s: sent.append(p)              # noqa: E731
    for mod in (os, posix):
        monkeypatch.setattr(mod, "kill", rec)
        monkeypatch.setattr(mod, "killpg", rec)
    PLUGIN._install_signal_guard()
    PLUGIN._install_signal_guard()                 # once: a guard is never wrapped again
    for mod in (os, posix):
        assert mod.kill.__wrapped__ is rec and mod.killpg.__wrapped__ is rec
        mod.kill(424242, 9)                        # a recorder's fake pid goes to the recorder
        with pytest.raises(PLUGIN.SignalRefusedByTestGuard):
            mod.kill(-1, 9)
    assert sent == [424242, 424242]
    PLUGIN._guard_state()["refused"].clear()


@pytest.mark.tree_scan
def test_no_code_binds_kill_early():
    """``from os import kill`` or ``posix.kill`` would bypass a guard installed on
    os.kill later. Today's tree has none."""
    root = ROOT
    out = subprocess.run(["git", "-C", str(root), "grep", "-n", "-E",
                          r"from os import [^#]*\bkill(pg)?\b|from posix import|\bposix\.kill(pg)?\b",
                          "--", "*.py", ":!extra-tests/testing/test_rsi_pytest.py", ":!testing/rsi_pytest.py"],
                         capture_output=True, text=True)
    assert out.stdout == "", out.stdout


_TERMINAL_CHILD = ("import signal, sys; sys.exit(signal.getsignal(signal.SIGHUP) != signal.SIG_DFL"
                   " or signal.getsignal(signal.SIGINT) is not signal.default_int_handler)")


@pytest.mark.parametrize("start, via", [("ignored", "plugin"), ("ignored", "ensure_signal_guard"),
                                        ("ignored", "ensure_modal_net"), ("terminal", "plugin")])
def test_every_test_starts_with_sigint_and_sighup_as_a_terminal_leaves_them(pytester, monkeypatch, start, via):
    """A runner started under nohup or a shell's `&` ignores SIGHUP or SIGINT, and every child a test spawns
    inherits the ignore. The plugin, or a bare run's fallback, gives each test of every unit SIGINT's default and a
    SIGHUP handler that does nothing, so a hangup to the test leaves it running and its children start with both at
    their defaults, and ignores them again after it. A run started with the defaults keeps them. The run is a
    process of its own, so a handler that lets a hangup kill or interrupt it fails this test, not the runner."""
    import signal
    hup = "is signal.SIG_DFL" if start == "terminal" else "not in (signal.SIG_IGN, signal.SIG_DFL)"
    hang_up = "    os.kill(os.getpid(), signal.SIGHUP)\n" if start == "ignored" else ""
    pytester.makepyfile(f"import os, signal, subprocess, sys\ndef test_terminal():\n"
                        f"    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler\n"
                        f"    assert signal.getsignal(signal.SIGHUP) {hup}\n{hang_up}"
                        f"    assert subprocess.run([sys.executable, '-c', {_TERMINAL_CHILD!r}]).returncode == 0\n")
    at = ("SIG_IGN", "SIG_IGN") if start == "ignored" else ("default_int_handler", "SIG_DFL")
    after = pytester.path / "after.json"
    pytester.makeconftest(f"import json, signal\nimport {PLUGIN_PATH.stem} as g\n"
                          f"def pytest_configure(config):\n    {'pass' if via == 'plugin' else f'g.{via}(config)'}\n"
                          f"def pytest_unconfigure(config):\n    open({str(after)!r}, 'w').write(json.dumps(\n"
                          f"        [signal.getsignal(signal.SIGINT) is signal.{at[0]},"
                          f" signal.getsignal(signal.SIGHUP) is signal.{at[1]}]))\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(PLUGIN_PATH.parent), os.environ.get("PYTHONPATH", "")]))
    sigs = (signal.SIGINT, signal.SIGHUP)
    saved = {s: signal.signal(s, getattr(signal, h)) for s, h in zip(sigs, at)}   # the run inherits SIG_IGN
    try:
        plugin = ("-p", PLUGIN_PATH.stem) if via == "plugin" else ()
        r = pytester.runpytest_subprocess("-p", "no:cacheprovider", *plugin, timeout=120)
    finally:
        for s, h in saved.items():
            signal.signal(s, h)
    r.assert_outcomes(passed=1)
    assert json.loads(after.read_text()) == [True, True], "the signals were not put back as the run started"


def test_a_swallowed_refusal_still_fails_the_test_and_the_marker_allows_the_own_group(pytester):
    pytester.makepyfile('''
import os
import pytest

@pytest.fixture
def sent(monkeypatch):
    import rsi_pytest_under_test as g
    out = []
    monkeypatch.setattr(os, "kill", lambda p, s: out.append(p))
    monkeypatch.setattr(os, "killpg", lambda p, s: out.append(p))
    g._install_signal_guard()                    # the guard over the recorders
    return out

def test_swallows(sent):
    try:
        os.kill(-1, 9)                 # a mocked Popen(pid=-1).kill() does exactly this
    except OSError:
        pass
    assert sent == []

@pytest.mark.own_group_signal
def test_own_group_on_purpose(sent):
    os.killpg(os.getpgrp(), 9)
    assert sent == [os.getpgrp()]
''')
    r = run(pytester)
    r.assert_outcomes(passed=2, errors=1)          # test_swallows passes its body, then errors at teardown
    assert "signal guard refused os.kill(-1, 9)" in r.stdout.str()


def test_a_refusal_outside_any_test_fails_the_run(pytester):
    """Swallowed in a module fixture's setup: no test claims it, the session does."""
    pytester.makepyfile('''
import os
import pytest

@pytest.fixture(scope="module", autouse=True)
def mod_setup():
    import rsi_pytest_under_test as g
    real = os.kill
    os.kill = g._make_guard(lambda p, s: None, "kill")
    try:
        os.kill(0, 9)
    except OSError:
        pass
    os.kill = real
    yield

def test_a():
    pass
''')
    r = run(pytester)
    assert r.ret != 0
    assert "refused, outside any test: os.kill(0, 9)" in (r.stderr.str() + r.stdout.str())


def test_a_nested_session_keeps_the_outer_state(guarded):
    kill, _killpg, _sent = guarded
    outer = PLUGIN._guard_state()
    with pytest.raises(PLUGIN.SignalRefusedByTestGuard):
        kill(0, 9)
    PLUGIN._signal_session_start(None)             # a pytester session starts in-process
    assert PLUGIN._guard_state() is not outer and PLUGIN._guard_state()["refused"] == []

    class _S:
        exitstatus = 0
    PLUGIN._signal_session_finish(_S())            # and ends: the outer state is back, untouched
    assert PLUGIN._guard_state() is outer and outer["refused"] == ["os.kill(0, 9)"]


def test_an_xdist_worker_refusal_outside_any_test_fails_the_controller(pytester, monkeypatch):
    """A worker's exit status never reaches the xdist
    controller, so its unclaimed refusals travel in workeroutput."""
    pytest.importorskip("xdist")
    monkeypatch.setenv("PYTHONPATH", str(PLUGIN_PATH.parent) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    pytester.makepyfile('''
import os
import pytest

@pytest.fixture(scope="module", autouse=True)
def mod_setup():
    import rsi_pytest as g
    real = os.kill
    os.kill = g._make_guard(lambda p, s: None, "kill")     # over a recorder: nothing real is sent
    try:
        os.kill(-1, 9)
    except OSError:
        pass
    os.kill = real
    yield

def test_a():
    pass

def test_b():
    pass
''')
    r = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-p", "rsi_pytest", "-n", "2")
    assert r.ret != 0, r.stdout.str()
    assert "outside any test: os.kill(-1, 9)" in (r.stderr.str() + r.stdout.str())



def test_the_guard_classes_load_without_xdist(pytester):
    """The class plugins carried xdist's pytest_testnodedown
    unmarked, so a run without xdist died with "unknown hook"."""
    pytester.makepyfile("def test_a():\n    pass\n")
    pytester.makeconftest('''
import rsi_pytest_under_test as g

def pytest_configure(config):
    g.ensure_signal_guard(config)
''')
    r = pytester.runpytest("-p", "no:cacheprovider", "-p", "no:xdist")
    assert r.ret == 0, r.stdout.str()
    r.assert_outcomes(passed=1)
    pm_conf = pytester.makeconftest('''
import rsi_pytest_under_test as g

def pytest_configure(config):
    g.ensure_modal_net(config)
''')
    r = pytester.runpytest("-p", "no:cacheprovider", "-p", "no:xdist")
    assert r.ret == 0, r.stdout.str()


def test_longest_first_hands_out_the_files_nearest_the_change_first(tmp_path, monkeypatch):
    """tier.py --since: a leg runs the files its reach.json reaches first, the fewest hops first, then
    the rest longest first; a group of several files is as near as its nearest."""
    units = {"slow.py": ["slow.py::t"], "far.py": ["far.py::t"], "near.py": ["near.py::t"],
             "group": ["other.py::t", "near2.py::t"]}
    secs = {"slow.py::t": 9.0, "far.py::t": 1.0, "near.py::t": 0.5, "other.py::t": 3.0, "near2.py::t": 0.1}
    assert PLUGIN.longest_first(units, secs, {"far.py": 3, "near.py": 1, "near2.py": 1}) == \
        ["group", "near.py", "far.py", "slow.py"]
    assert PLUGIN.longest_first(units, secs, {}) == PLUGIN.longest_first(units, secs)
    monkeypatch.delenv("RSI_REACH_FILE", raising=False)
    assert PLUGIN.reach_hops() == {}
    reach = tmp_path / "reach.json"
    monkeypatch.setenv("RSI_REACH_FILE", str(reach))
    assert PLUGIN.reach_hops() == {}                          # named but absent: today's order
    reach.write_text(json.dumps({"files": {"a.py": 2, "b.py": "x"}}))
    assert PLUGIN.reach_hops() == {"a.py": 2}


def test_every_pytest_runs_the_resolved_toolkit_first_on_path(pytester, monkeypatch, tmp_path):
    """A shell older than a toolkit move keeps the old release first on PATH; the plugin pins the
    toolkit rsi_core resolves (rsi_core.toolkit.pin_path), so a bare nvcc in a test runs it."""
    from rsi_core import toolkit
    pinned, links = str(tmp_path / "cuda-new" / "bin"), str(tmp_path / "oracle" / "bin")
    monkeypatch.setattr(toolkit, "compile_bin", lambda: pinned)
    monkeypatch.setattr(toolkit, "oracle_bin", lambda: links)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "cuda-old" / "bin"), os.environ.get("PATH", "")]))
    pytester.makepyfile(f"import os\ndef test_a():\n    assert os.environ['PATH'].split(os.pathsep)[:2] == {[links, pinned]!r}\n")
    run(pytester).assert_outcomes(passed=1)


def test_every_run_names_its_toolkit_just_before_the_rsi_line(pytester, monkeypatch):
    """Each pytest's log names the nvcc, ptxas and nvdisasm it ran with (rsi_core.toolkit.resolved), on the
    controller, just before the [rsi] summary, so a rerun's log or a bare run's says which toolkit passed or
    failed. Its "[rsi toolkit]" prefix is not the "[rsi]" one the runner and triage read as the summary."""
    from rsi_core import toolkit
    monkeypatch.setattr(toolkit, "resolved", lambda: {
        "nvcc": {"path": "/c/bin/nvcc", "version": "13.5.37"}, "ptxas": {"path": "/c/bin/ptxas", "version": "13.5.37"},
        "nvdisasm": {"path": None, "version": None, "why": "no oracle here"}})
    pytester.makepyfile("def test_a(): pass\n")
    r = run(pytester, "--tier", "cpu")
    lines = r.stdout.lines
    k = next(i for i, ln in enumerate(lines) if ln.startswith("[rsi] unit="))
    assert lines[k - 1] == ("[rsi toolkit] nvcc 13.5.37 (/c/bin/nvcc), ptxas 13.5.37 (/c/bin/ptxas), "
                            "nvdisasm unavailable (no oracle here)"), lines
    assert sum(ln.startswith("[rsi toolkit]") for ln in lines) == 1
    monkeypatch.setattr(toolkit, "resolved", lambda: 1 / 0)          # a toolkit that cannot be read prints nothing
    assert not any(ln.startswith("[rsi toolkit]") for ln in run(pytester, "--tier", "cpu").stdout.lines)


def test_rsi_skips_ok_lets_a_test_and_a_module_skip_under_tier(pytester, monkeypatch):
    """Off Linux the tier runner sets RSI_SKIPS_OK=1: a platform skip is then reported, not a failure."""
    pytester.makepyfile(test_one="import pytest\ndef test_s(): pytest.skip('needs /proc')\n",
                        test_two="import pytest\npytest.skip('needs strace', allow_module_level=True)\n")
    monkeypatch.setenv("RSI_SKIPS_OK", "1")
    run(pytester, "--tier", "cpu").assert_outcomes(skipped=2)
    monkeypatch.delenv("RSI_SKIPS_OK")
    assert run(pytester, "--tier", "cpu").ret == pytest.ExitCode.TESTS_FAILED
