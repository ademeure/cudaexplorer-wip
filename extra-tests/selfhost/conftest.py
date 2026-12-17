"""The self-hosted studio's tests (studio/cloud/selfhost): its modules, the front door's and this folder's helpers
on the import path, and the door's process globals and the time module kept as each test found them."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parents[1] / "studio/cloud"
for _p in (CLOUD / "selfhost", CLOUD, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import linux_only                                 # noqa: E402  (the path above)


def pytest_configure(config):
    linux_only.register(config)


def pytest_collection_modifyitems(config, items):
    """A test marked linux is skipped on macOS (linux_only.py)."""
    linux_only.skip_on_macos(items)


# The two autouse fixtures below patch through a MonkeyPatch of their own, not the test's `monkeypatch`, so that the
# test's own patches are undone before door_globals_left_as_found looks at what the test left.

@pytest.fixture(autouse=True)
def not_under_a_service():
    """Each test runs as it does from a shell, outside any systemd service. Under one, INVOCATION_ID makes
    _kg_common.child_scope probe systemd-run with After= the runner's own unit, which can wait 30 s per probe. A test
    of child_scope under a service sets the variable itself (test_selfhost.py)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("INVOCATION_ID", raising=False)
        yield


DOOR_GLOBALS = ("AUDIT_FILE", "KSCOPE", "VIEWER")     # what Supervisor.start_door sets for its whole process


@pytest.fixture(autouse=True)
def door_globals_left_as_found():
    """A test that leaves frontdoor's AUDIT_FILE set, as Supervisor.start_door sets it, sends the audit lines of every
    later test into its own tmp door.log. One that leaves KSCOPE or VIEWER set sends their requests to its backends.
    Such a test fails here, and the values go back so that no later test pays for it."""
    door = sys.modules.get("frontdoor")
    before = {name: getattr(door, name) for name in DOOR_GLOBALS} if door else None
    yield
    door = sys.modules.get("frontdoor")
    if door is None:
        return
    if before is None:   # imported during this test: AUDIT_FILE starts as None, KSCOPE and VIEWER as its constants
        consts = sys.modules["_frontdoor_consts"]
        before = {"AUDIT_FILE": None, "KSCOPE": consts.KSCOPE, "VIEWER": consts.VIEWER}
    left = sorted(name for name, value in before.items() if getattr(door, name) != value)
    for name in left:
        setattr(door, name, before[name])
    assert not left, (f"this test left frontdoor's {left} changed: request door_globals_put_back before it runs "
                      "Supervisor.start_door or frontdoor.standalone_server")


@pytest.fixture()
def door_globals_put_back(monkeypatch):
    """For a test that runs the real Supervisor.start_door: monkeypatch's own copies of the door's process globals,
    so they go back after the test."""
    import frontdoor
    for name in DOOR_GLOBALS:
        monkeypatch.setattr(frontdoor, name, getattr(frontdoor, name))


#: the time module's own functions as this conftest found them on its import, before any test ran
TIME_FUNCTIONS = {name: value for name, value in vars(time).items() if callable(value)}


@pytest.fixture(autouse=True)
def time_left_as_found():
    """A test that replaces a function of the time module itself (time.sleep, time.monotonic, ...) replaces it for
    every module in the process, so a test fails when it leaves one replaced: it should set a module_clock.Clock as
    the code under test's own `time` instead."""
    yield
    left = sorted(name for name, value in TIME_FUNCTIONS.items() if vars(time).get(name) is not value)
    assert not left, (f"this test left the time module's own {left} replaced: set a module_clock.Clock as the code "
                      "under test's own `time` instead")


@pytest.fixture(scope="session")
def isolated_python(tmp_path_factory):
    """A Python that finds the repository's packages and this run's dependencies even when started with -I, as the
    studio starts its children from a release's venv. tests/unit.py names the packages in PYTHONPATH, which -I drops,
    so this venv lists them, and the run's own site-packages, in a .pth of its own."""
    venv = tmp_path_factory.mktemp("isolated-python")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    site = next(venv.glob("lib/python3*/site-packages"))
    wanted = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    wanted += [p for p in sys.path if p.endswith("site-packages") and Path(p).is_dir()]
    (site / "cudaexplorer-tests.pth").write_text("".join(f"{p}\n" for p in dict.fromkeys(wanted)))
    return venv / "bin/python"


@pytest.fixture(autouse=True)
def children_find_the_repository(isolated_python):
    """Every child a test starts with sys.executable, the installer's and the supervisor's included, is that
    Python."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "executable", str(isolated_python))
        yield
