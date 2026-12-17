"""tests/conftest.py gives every test a fresh auto_install config.

The two helper tests below form a leak and a victim. The last test runs them
in order in one process, the way xdist can place them on one worker. Without
the conftest reset the victim sees the leaked key and fails.
"""

import os
import subprocess
import sys

import torch_graph.auto_install as ai

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_a_configure_call_sets_a_key():
    ai.configure(capture_optimizer=False, verbose=False)
    assert ai._config.capture_optimizer is False


def test_a_test_starts_from_the_defaults():
    assert ai._config == ai.AutoInstallConfig()


def test_a_key_does_not_reach_the_next_test_in_the_same_process():
    me = os.path.relpath(os.path.abspath(__file__), _ROOT)
    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "-p", "no:randomly",
         me + "::test_a_configure_call_sets_a_key",
         me + "::test_a_test_starts_from_the_defaults"],
        cwd=_ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "2 passed" in r.stdout, r.stdout[-3000:]
