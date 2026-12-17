"""Fixtures for the test runner's own tests: testing/ on sys.path, and every cache and ledger in the test's own
directory, so no test reads or writes the machine's durations, import cache or flake ledger."""
import importlib.util
import sys
from pathlib import Path

import pytest

TESTING = str(Path(__file__).resolve().parents[2] / "testing")
if TESTING not in sys.path:
    sys.path.insert(0, TESTING)

# These tests need the runner's own environment (testing/tier.py's dependencies: pytest-xdist, psutil), which make
# extra-tests' environment leaves out, so a plain run there leaves the folder out; the testing unit's leg runs it.
if any(importlib.util.find_spec(m) is None for m in ("xdist", "psutil")):
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture(autouse=True)
def _caches_are_the_tests_own(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("RSI_FLAKE_LEDGER", str(tmp_path / "flake-ledger.jsonl"))
    monkeypatch.setenv("TIER_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("RSI_DURATIONS_DIR", raising=False)
    monkeypatch.delenv("RSI_SKIPS_OK", raising=False)      # the plugin's own controls test the strict rule
    for name in ("KG_MEM_MAX_GB", "KG_MEM_RESERVE_GB", "KG_CPUS", "SLOT", "UNITS", "QUICK_BASE", "SAMPLE",
                 "SAMPLE_SEED", "WHOLE", "TIER_LEG_DEADLINE"):
        monkeypatch.delenv(name, raising=False)
