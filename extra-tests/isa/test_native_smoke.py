"""sass-isa/tools/stall/native_smoke.py, the deploy smoke of the native walks (run it where the scheduler is
deployed): it fails loudly on a library it cannot load, and passes only on identical
answers from both walks."""
import os
import subprocess
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SMOKE = os.path.join(_ROOT, "sass-isa", "tools", "stall", "native_smoke.py")


@pytest.fixture(autouse=True)
def private_image_cache(tmp_path, monkeypatch):
    """The smoke loads real synth tiers, whose sassrw images go under XDG_CACHE_HOME: under
    tmp_path, never the user's cache, for the subprocess runs (_smoke passes os.environ on) and
    the in-process ones alike."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))


def _ready():
    """Why the native runs cannot happen here, or None: they compile the shipped demos with nvcc and need
    the three native libraries built."""
    from rsi_core import toolkit
    if toolkit.cuda_tool("nvcc") is None:
        return "no nvcc: the smoke compiles the shipped demos"
    import native_smoke
    missing = [name for name, loaded, _line in native_smoke.libraries() if not loaded]
    return f"native libraries not built: {', '.join(missing)}" if missing else None


@pytest.fixture
def native():
    why = _ready()
    if why:
        pytest.skip(why)


def _smoke(env, *args):
    return subprocess.run([sys.executable, SMOKE, *args], capture_output=True, text=True,
                          timeout=600, env={**os.environ, **env})


def test_a_missing_library_fails_the_smoke(tmp_path):
    empty = tmp_path / "bundle"
    empty.mkdir()
    out = _smoke({"SASS_NATIVE_WALK_LIB": str(tmp_path / "libstallwalk.so"),
                  "VB_NATIVE_LIB": str(tmp_path / "libcfgwalk.so"),
                  "SASSRW_NATIVE_LIB": str(tmp_path / "libsassrw.so"),
                  "SASS_SCHED_DATA": str(empty),
                  "XDG_CACHE_HOME": str(tmp_path / "xdg")})
    assert out.returncode == 1, out
    lines = out.stdout.splitlines()
    assert lines[0].startswith("knobs as deployed: "), lines
    assert lines[1].startswith("libstallwalk: NOT LOADED, so its walks would run in Python: "
                               "no native library at "), lines
    assert lines[2].startswith("libcfgwalk: NOT LOADED"), lines
    assert lines[3].startswith("libsassrw: NOT LOADED"), lines
    for lib in ("libstallwalk", "libcfgwalk", "libsassrw"):
        assert f"FAIL {lib} is not loaded" in lines, lines


def test_the_demo_kernels_give_identical_answers_natively(native):
    out = _smoke({}, "--arch", "sm_100a,sm_120a")
    assert out.returncode == 0, out.stdout + out.stderr[-2000:]
    assert out.stdout.splitlines()[-1].startswith("native walks: OK, 2 kernel(s) identical"), out.stdout


def test_a_second_smoke_in_one_process_passes_on_the_schedulers_kept_classifications(native, monkeypatch):
    """The second run's scheduler answers every classification from its memos, so libsassrw makes
    no new call for it; its count is the process's, so a healthy deployment still passes. A third
    run with SASSRW_NATIVE=0 fails all the same, on the classify call the smoke makes itself
    (native_smoke.probe): the earlier runs' answers do not vouch for a deployment that has turned
    the port off."""
    import native_smoke
    for knob in native_smoke.KNOBS:
        monkeypatch.setenv(knob, "1")
    assert native_smoke.main(["--arch", "sm_120a"]) == 0
    assert native_smoke.probe()
    assert native_smoke.main(["--arch", "sm_120a"]) == 0
    monkeypatch.setenv("SASSRW_NATIVE", "0")
    assert not native_smoke.probe()
    assert native_smoke.main(["--arch", "sm_120a"]) == 1


def test_a_deployment_whose_knobs_say_python_fails_the_smoke(native):
    """The first run keeps the environment's knobs, so the service's own environment is checked."""
    out = _smoke({"SASS_NATIVE_WALK": "0", "VB_NATIVE_WALK": "0", "SASSRW_NATIVE": "0"},
                 "--arch", "sm_120a")
    assert out.returncode == 1, out.stdout + out.stderr[-2000:]
    lines = out.stdout.splitlines()
    assert lines[0] == ("knobs as deployed: SASS_NATIVE_WALK='0', VB_NATIVE_WALK='0', "
                        "SASSRW_NATIVE='0'"), lines
    for lib in ("libstallwalk", "libcfgwalk", "libsassrw"):
        assert any(line.startswith("FAIL ") and f"{lib} answered nothing with the knobs as deployed"
                   in line for line in lines), lines


def test_a_deployment_that_runs_only_sass_rw_in_python_fails_the_smoke(native):
    """libsassrw counts as the other two do: with only its knob at 0, the smoke fails on it alone."""
    out = _smoke({"SASSRW_NATIVE": "0"}, "--arch", "sm_120a")
    assert out.returncode == 1, out.stdout + out.stderr[-2000:]
    fails = [line for line in out.stdout.splitlines() if line.startswith("FAIL ")]
    assert any("libsassrw answered nothing with the knobs as deployed" in line
               for line in fails), out.stdout
    # the synth tier then loads as Python tables, so the forced native run may not count either
    assert all("libsassrw" in line for line in fails), out.stdout
