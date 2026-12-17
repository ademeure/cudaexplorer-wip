"""The starting kernels' bake before an update's switch, on the self-host side (_kg_service.py bake_starting_ahead):
it reads the record the live front keeps beside the bake it stands on (live_inputs), runs the new release's bake in
the environment that front's will have after the switch (starting_ahead_env), and makes none for a release of
another bundle. No bake runs here: the release's stamps and the bundle identity are stand-ins."""
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "studio/cloud/selfhost"), str(HERE.parents[1] / "studio/cloud")]
import _kg_service  # noqa: E402
import installer  # noqa: E402
import kernelgod  # noqa: E402

LIVE, NEW = "a" * 40, "b" * 40


@pytest.fixture()
def kg(tmp_path, monkeypatch):
    """KG_HOME with two releases, current linking to the live one, and stand-in stamps that name each release's
    folder as its commit."""
    home = tmp_path / "kg"
    for name in ("live", "new"):
        (home / "releases" / name / "repo").mkdir(parents=True)
    (home / "current").symlink_to(home / "releases" / "live")
    monkeypatch.setenv("KG_HOME", str(home))
    monkeypatch.setattr(kernelgod, "release_stamps", lambda root: {
        "KSCOPE_RELEASE_SHA": LIVE if Path(root).resolve().name == "live" else NEW, "KSCOPE_DEPLOY_HOST": "selfhost"})
    monkeypatch.setattr(kernelgod, "lock_pin", lambda root, pkg: "13.5.37")
    return home


def test_the_bake_ahead_runs_in_the_new_release_with_the_fronts_other_paths_as_written(kg):
    live, new, current = (kg / "releases/live").resolve(), (kg / "releases/new").resolve(), kg / "current"
    (new / installer.GUEST_SCHED).mkdir()
    front = {"PYTHONPATH": f"{current}/repo/core:{current}/pylink:{current}/./sched/x",
             "LINEINFO_SPLIT_RELEASE_PCH": f"{live}/pch", "CUDA_HOME": f"{current}/toolchains/cuda",
             "OTHER": f"{current}/repository/x", "SITE": "//host/share", "KSCOPE_RELEASE_SHA": LIVE,
             "KSCOPE_GUEST_SCHED": f"{live}/{installer.GUEST_SCHED}", "KG_ORACLE_BUILD": "13.4.92"}
    env = _kg_service.starting_ahead_env(front, kg / "releases/new")
    assert env["PYTHONPATH"] == f"{new}/repo/core:{new}/pylink:{new}/sched/x"
    assert env["LINEINFO_SPLIT_RELEASE_PCH"] == f"{new}/pch"
    assert env["CUDA_HOME"] == f"{current}/toolchains/cuda"       # the shared toolkit, as the new front spells it
    assert env["OTHER"] == f"{current}/repository/x" and env["SITE"] == "//host/share"
    assert env["KSCOPE_RELEASE_SHA"] == NEW and env["KG_ORACLE_BUILD"] == "13.5.37"
    assert env["KSCOPE_GUEST_SCHED"] == f"{new}/{installer.GUEST_SCHED}"


def _record(kg, name, sha, ahead=False, arch="sm_90a"):
    folder = kg / "data/kscope/people" / _kg_service.STARTING_DIR / name
    folder.mkdir(parents=True)
    (folder / _kg_service.BAKE_INPUTS).write_text(json.dumps(
        {"arch": arch, "ahead": ahead, "settings": {}, "env": {"KSCOPE_RELEASE_SHA": sha}}))
    return folder / _kg_service.BAKE_INPUTS


def test_only_a_record_the_live_front_made_is_read(kg):
    assert _kg_service.live_inputs("sm_90a") is None
    _record(kg, "sm_90a-old", "c" * 40)                     # a front of an older release
    _record(kg, "sm_90a-ahead", LIVE, ahead=True)           # a bake made ahead, not a front's
    _record(kg, "sm_100a-1", LIVE, arch="sm_100a")          # another arch
    assert _kg_service.live_inputs("sm_90a") is None
    mine = _record(kg, "sm_90a-front", LIVE)
    assert _kg_service.live_inputs("sm_90a") == mine


def test_a_release_of_another_bundle_gets_no_bake_ahead_and_a_box_without_a_record_says_nothing(kg, monkeypatch,
                                                                                                  capsys):
    monkeypatch.setattr(kernelgod, "serve_arch", lambda cfg: "sm_90a")
    ran = []
    monkeypatch.setattr(_kg_service, "run_in_bake_scope", lambda *a, **k: ran.append(a))
    deadline = kernelgod.time.monotonic() + 600
    _kg_service.bake_starting_ahead(kg / "releases/new", {}, deadline)
    assert capsys.readouterr().out == "" and not ran
    _record(kg, "sm_90a-front", LIVE)
    bundles = {"live": "1" * 40, "new": "2" * 40}
    monkeypatch.setattr(_kg_service.hotupdate, "identity", lambda rel: {"bundle_commit": bundles[Path(rel).name]})
    _kg_service.bake_starting_ahead(kg / "releases/new", {}, deadline)
    said = capsys.readouterr().out
    assert "none made" in said and "comes from bundle 2222222222 and the live one from 1111111111" in said and not ran
    bundles["new"] = bundles["live"]
    _kg_service.bake_starting_ahead(kg / "releases/new", {}, kernelgod.time.monotonic() + 30)
    assert re.search(r"none made .*: only (29|30) s of the fast-load bake's bound was left", capsys.readouterr().out)
    assert not ran
    _kg_service.bake_starting_ahead(kg / "releases/new", {}, deadline)
    assert len(ran) == 1 and "--release-as" in ran[0][1]
    assert "starting kernels' bake before the switch:" in capsys.readouterr().out
