"""verify_barriers.py --selfcheck and --cubin: each probe fires its rule on the violation and stays
silent on the fix, and the command line refuses to run without a mode."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import analyze_deps
import sass_rw
from analyze_deps import DEFAULT_PIPES, load_pipes
from barrier_scan import blocking
from barrier_selfcheck import CFG_PROBES, SELFCHECK_PROBES, SELFCHECK_X_ROWS, _selfchecks, selfcheck_go

VERIFY = Path(__file__).resolve().parents[2] / "sass-isa" / "tools" / "stall" / "verify_barriers.py"


@pytest.fixture(autouse=True, scope="module")
def analytic_classify():
    # The probes were written against the analytic read/write rules, so the learned table stays out.
    sass_rw.LEARNED = {}
    analyze_deps.cls_cache.clear()
    if os.path.exists(DEFAULT_PIPES):
        load_pipes(DEFAULT_PIPES)


def _rules(hz):
    return sorted({h.rule for h in blocking(hz)})


def _probe_id(name):
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


@pytest.mark.parametrize("rows, kw, want", [p[1:] for p in SELFCHECK_PROBES + CFG_PROBES],
                         ids=[_probe_id(p[0]) for p in SELFCHECK_PROBES + CFG_PROBES])
def test_probe(rows, kw, want):
    assert _rules(selfcheck_go(rows, **kw)) == sorted(want)


def test_probe_names_are_unique():
    names = [_probe_id(p[0]) for p in SELFCHECK_PROBES + CFG_PROBES]
    assert len(names) == len(set(names))


def test_x1_x2_are_info_idioms():
    """X1 and X2 are legal idioms: they fire as INFO, never blocking."""
    hz = selfcheck_go(SELFCHECK_X_ROWS)
    x1 = [h for h in hz if h.rule == "X1"]
    x2 = [h for h in hz if h.rule == "X2"]
    assert x1 and x2
    assert all(h.sev == "INFO" for h in x1 + x2)
    assert blocking(hz) == []


def test_every_selfcheck_passes():
    failed = [label for label, _detail, ok, _fail, _why, _more in _selfchecks() if not ok]
    assert failed == []


def test_selfcheck_command_reports_all_ok():
    out = subprocess.run([sys.executable, str(VERIFY), "--selfcheck"], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert out.stdout.rstrip().endswith("selfcheck: ALL OK")


def test_the_command_needs_a_mode():
    out = subprocess.run([sys.executable, str(VERIFY)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 2 and "--cubin or --selfcheck" in out.stderr
