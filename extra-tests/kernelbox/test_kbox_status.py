"""Unit tests for the shared-pool status formatter (kbox_status.format_status).
Network-free."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "studio" / "kernelbox" / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

try:
    import kbox_status as ks
except Exception:  # pragma: no cover
    ks = None

pytestmark = pytest.mark.skipif(ks is None, reason="kbox_status unimportable")


def _sched_status(*, cls="human", h_run=2, h_pend=1, l_run=1, l_pend=4,
                  llm_share=0.24, floor=0.20, met=True):
    return {
        "your_class": cls, "your_tier": "standard",
        "gpu_queue": {
            "concurrency": 6, "waiting": h_pend + l_pend, "total_served": 142,
            "active_count": h_run + l_run, "priority_scheduler": True,
            "scheduler": {
                "running": {"human": h_run, "llm": l_run},
                "pending": {"human": h_pend, "llm": l_pend},
                "recent_gpu_share": {"human": 1 - llm_share, "llm": llm_share,
                                     "llm_floor": floor, "llm_floor_met": met},
            },
        },
    }


def test_format_priority_human():
    out = ks.format_status(_sched_status(cls="human"))
    assert "priority scheduler: ON" in out
    assert "human:  running 2  pending 1" in out
    assert "floor 20%" in out and "recent share 24%" in out and "MET" in out
    assert "bursts ahead" in out


def test_format_priority_llm_below_floor():
    out = ks.format_status(_sched_status(cls="llm", llm_share=0.05, met=False))
    assert "BELOW" in out
    assert "llm-class" in out and "below target" in out


def test_format_priority_off():
    out = ks.format_status({
        "your_class": "human", "your_tier": "admin",
        "gpu_queue": {"concurrency": 1, "waiting": 0, "active_count": 0,
                      "total_served": 5},
    })
    assert "priority scheduler: OFF (FIFO)" in out
    assert "you: class=human  tier=admin" in out


def test_format_robust_to_missing():
    assert "(no status)" == ks.format_status(None)
    out = ks.format_status({})           # no fields → must not crash
    assert "status" in out.lower()


def test_share_bar_widths():
    assert ks._bar(0.0) == "·" * 16
    assert ks._bar(1.0) == "█" * 16
    assert "█" in ks._bar(0.5) and "·" in ks._bar(0.5)


def test_format_shows_warm_floor():
    st = {"your_class": "human", "your_tier": "admin",
          "gpu_queue": {"concurrency": 8, "active_count": 2, "waiting": 0,
                        "total_served": 1},
          "gpu_keepwarm": {"config": {"min_containers": 3},
                           "last_result": {"armed": True}}}
    out = ks.format_status(st)
    assert "warm floor: 3 container(s) (armed)" in out
    # absent keepwarm → no warm-floor line
    del st["gpu_keepwarm"]
    assert "warm floor" not in ks.format_status(st)
