"""studio/gateway's tests: the gateway's folder, this one and the self-host tests' helpers on the import path, and
files a test writes kept private."""
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
# module_clock lives beside the self-host tests, which share it
for _p in (HERE.parents[1] / "studio/gateway", HERE, HERE.parent / "selfhost"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import linux_only                                 # noqa: E402  (the path above)


def pytest_configure(config):
    linux_only.register(config)


def pytest_collection_modifyitems(config, items):
    """A test marked linux is skipped on macOS (linux_only.py)."""
    linux_only.skip_on_macos(items)


@pytest.fixture(autouse=True)
def _private_files():
    """Files a test writes are its user's alone, as setup.sh writes gateway.env and key.pem, so the gateway reads them
    with no WARNING (proxy.py _read_secret, kg-edge config.rs read_secret_file) and a test that counts the gateway's
    stderr lines counts only its own. A test that needs a wider mode sets it with chmod. A subprocess inherits this
    umask, so a test that asserts a mode setup.sh or start.sh sets must run it under umask 022."""
    old = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(old)
