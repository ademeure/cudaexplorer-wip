"""Shared pytest setup for the torch-graph suite (the package lives in ``torchgraph/``).

The suite needs PyTorch, which the quick and extra CPU suites (tests/unit.py, tests/extra.py) do not
install, so without torch every file here is left out of collection. Run it in an environment with
the ``torch`` extra, as torchgraph/TESTS.md describes.

Every test starts from ``AutoInstallConfig()`` defaults.

``auto_install.configure()`` merges into one process-global ``_config``, so a
key one test sets stays set for every later test on the same xdist worker.
test_multi_step.py sets ``capture_optimizer=False`` and never restored it; when
xdist placed a test_standalone.py test after it on the same worker, the
standalone script was built with no optimizer aten, and its loss drifted 0.4
from the live replay at step 1 (2 of 5 ``-n4`` runs). The same leak came once
before from test_capture_edges.py (see its fixture docstring).
Per-file fixtures kept missing it, so this one resets the config for all of
them.

This file must not import ``torch_graph.auto_install``: importing it patches
``torch.compile`` for the whole process. The reset runs only once some test
module has loaded it; until then the config is still the import-time default.
"""

import atexit
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
# torchgraph/ for torch_graph and tg_opdump, this folder for test_models.py, and the packages the
# KernelBox handoff tests import, so a bare pytest needs no PYTHONPATH
_PATHS = [str(p) for p in (_REPO / "torchgraph", _HERE, _REPO / "core", _REPO / "studio/kernelbox/python",
                            _REPO / "studio/kerneltools/python", _REPO / "studio/kernelscope/src", _REPO / "studio")]
for _p in reversed(_PATHS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# test_models.py is the model zoo that extract and kbox_render tests import, not a test module
collect_ignore = ["test_models.py", "test_repo", "fixtures"]
HAVE_TORCH = importlib.util.find_spec("torch") is not None
if not HAVE_TORCH:
    collect_ignore_glob = ["test_*.py"]

try:
    from rsi_core import live_optin
except ImportError:
    live_optin = None

_LIVE_MARKER = live_optin.MARKER if live_optin is not None else "live_gpu"

# No REAL KernelBox boundary without the live opt-in. A plain pytest never reaches one: a test
# marked live_gpu (test_kbox_remote.py's live check) runs only with KG_LIVE=1 plus an explicit
# KBOX_MCP_URL or KBOX_MCP_BOUNDARY (rsi_core/live_optin.py). Without the opt-in the session sees
# no boundary variable, no registry and an empty config dir, removed when the run ends. Only when
# this suite runs, so that a run of the other extra tests without torch keeps its environment.
if HAVE_TORCH:
    # the scripts the tests run in a child Python (fixture builders, rendered scripts) import the
    # same packages, as they would from an install
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [*_PATHS, *(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p not in _PATHS)])

if live_optin is not None and HAVE_TORCH:
    _NO_KBOX = tempfile.mkdtemp(prefix="tg-test-no-kbox-")
    atexit.register(shutil.rmtree, _NO_KBOX, ignore_errors=True)
    live_optin.blind(empty_config_dir=_NO_KBOX)


def pytest_configure(config):
    how = live_optin.HOW if live_optin is not None else "KG_LIVE=1 + KBOX_MCP_BOUNDARY"
    config.addinivalue_line(
        "markers", f"{_LIVE_MARKER}: dispatches to a real KernelBox "
        f"boundary; runs only with {how}")
    config.addinivalue_line("markers", "gpu: needs a local CUDA device")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """A closed live gate skips before any fixture is set up, and so does a ``gpu`` test without a
    CUDA device."""
    if item.get_closest_marker("gpu"):
        import torch
        if not torch.cuda.is_available():
            pytest.skip("needs a CUDA device")
    if item.get_closest_marker(_LIVE_MARKER):
        if live_optin is None:
            pytest.skip("live_gpu tests require rsi_core")
        why = live_optin.closed_reason()
        if why:
            pytest.skip(why)


@pytest.fixture(autouse=True)
def _live_gpu(request, monkeypatch):
    """A ``live_gpu`` test runs only on the boundary the environment names
    (a URL alone hides the registry), or fails."""
    if request.node.get_closest_marker(_LIVE_MARKER):
        if live_optin is None:
            pytest.skip("live_gpu tests require rsi_core")
        why = live_optin.closed_reason()
        if why:
            pytest.skip(why)
        for k, v in live_optin.live_env().items():
            monkeypatch.setenv(k, v)
        bad = live_optin.misrouted()
        if bad:
            pytest.fail(bad, pytrace=False)
    yield


def _reset_auto_install_config():
    ai = sys.modules.get("torch_graph.auto_install")
    if ai is not None and hasattr(ai, "AutoInstallConfig"):
        ai._config = ai.AutoInstallConfig()


@pytest.fixture(autouse=True)
def _fresh_auto_install_config():
    _reset_auto_install_config()
    yield
    _reset_auto_install_config()


@pytest.fixture(scope="session")
def opdump_v2_dumps(tmp_path_factory):
    """{stem: path}: every OPDUMP golden fixture captured again and written
    by today's writer (torchgraph-opdump@2). The committed fixtures are the
    v1 files; test_opdump_records.py and test_opdump_golden.py check the
    two render and read the same.

    make_fixtures.py builds them in a fresh interpreter. Built inside the
    test process, the opt_adamw capture came out with different parameter
    and optimizer-state values in 1 of 4 xdist runs of the torchgraph
    suite (never alone or serially): state left by an earlier test in the
    same worker. The goldens then failed on their input data."""
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    fix = Path(__file__).resolve().parent / "fixtures" / "opdump_v1"
    spec = importlib.util.spec_from_file_location(
        "opdump_make_fixtures", fix / "make_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # dsv4_spellings is not a writer dump
    stems = [s for s in mod.builders() if s != "dsv4_spellings"]
    out = tmp_path_factory.mktemp("opdump_v2")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("TORCH_GRAPH_DUMP_")}
    proc = subprocess.run(
        [sys.executable, str(fix / "make_fixtures.py"), "--out", str(out),
         *stems], env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, (
        f"make_fixtures.py failed ({proc.returncode}):\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
    paths = {stem: out / f"{stem}.h5" for stem in stems}
    missing = [s for s, p in paths.items() if not p.is_file()]
    assert not missing, f"make_fixtures.py wrote no {missing}"
    return paths


@pytest.fixture
def capture_state():
    # Import only on demand: importing auto_install patches torch.compile.
    loaded, compile_before = "torch_graph.auto_install" in sys.modules, None
    import torch
    compile_before = torch.compile
    import torch_graph.auto_install as ai
    patched = loaded and ai._real_torch_compile is not None and compile_before is not ai._real_torch_compile
    config = ai.get_config()
    ai.unpatch()
    ai.reset()
    ai._registered_optimizers.clear()
    torch.compiler.reset()
    try:
        yield ai
    finally:
        ai.unpatch()
        ai.reset()
        ai._registered_optimizers.clear()
        ai._config = config
        torch.compiler.reset()
        if patched:
            ai.patch()


@pytest.fixture(scope="module")
def open_viewer(tmp_path_factory):
    """open_viewer(html) -> a Playwright page with that viewer page open, in one headless Chromium per
    test module. It skips when Playwright or its Chromium is missing, and a page error fails the test
    module at its end."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as e:  # no browser build on this box
            pytest.skip(f"chromium does not start: {e}")
        errors = []

        def open_page(html):
            path = tmp_path_factory.mktemp("viewer") / "graph.html"
            path.write_text(html)
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(path.as_uri())
            assert not errors, errors
            return page

        yield open_page
        assert not errors, errors
        browser.close()
