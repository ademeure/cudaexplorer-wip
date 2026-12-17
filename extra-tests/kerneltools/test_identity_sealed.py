"""In a deployed image the verifier's identity is computed once, not on every use (KBOX_IDENTITY_WATCH=sealed)."""
import sys
import types

import pytest

from kerneltools.sassedit import identity


@pytest.fixture
def looked(monkeypatch):
    calls = {"identity": 0, "stale": 0}
    memo = {}

    def compute(arch=None, *, capture=False):
        calls["identity"] += 1
        return {"trees": "t", "n": calls["identity"]}

    def stale():
        calls["stale"] += 1
        return None
    monkeypatch.setattr(identity, "_identity", compute)
    monkeypatch.setattr(identity, "_stale_process_now", stale)
    # what these read otherwise needs the native libraries
    monkeypatch.setattr(identity, "env_tuple", lambda: ("the environment",))
    monkeypatch.setattr(identity, "_sched", lambda: types.SimpleNamespace(_sched_data_dir=lambda: "/data"))
    monkeypatch.setattr(identity, "_memo", lambda name: memo.setdefault(name, {}))
    return calls


def test_a_sealed_image_looks_once(monkeypatch, looked):
    monkeypatch.setenv("KBOX_IDENTITY_WATCH", "sealed")
    first = identity.identity()
    assert all(identity.identity("sm_89", capture=c) is first for c in (False, True))
    assert identity._stale_process() is None and identity._stale_process() is None
    assert looked == {"identity": 1, "stale": 1}
    monkeypatch.setitem(sys.modules, "a_module_loaded_later", types.ModuleType("a_module_loaded_later"))
    identity.identity(), identity._stale_process()
    assert looked == {"identity": 1, "stale": 1}        # a tool that loads more of the image changes nothing
    monkeypatch.setattr(identity, "env_tuple", lambda: ("another environment",))
    identity.identity(), identity._stale_process()
    assert looked == {"identity": 2, "stale": 2}


def test_a_capture_after_a_lookup_still_asks_whether_the_process_may_vouch(monkeypatch, looked):
    """A lookup held the identity without the process check, and every later capture returned it,
    so a refusal (here an undeclared knob, as once cost a release its starters) never stopped a record."""
    why = "a loaded module reads knobs env.tsv does not declare: X"
    monkeypatch.setenv("KBOX_IDENTITY_WATCH", "sealed")
    monkeypatch.setattr(identity, "_stale_process_now", lambda: why)
    assert identity.identity() is not None                  # a lookup holds it
    assert identity.identity(capture=True) is None and identity.last_refusal() == why
    assert identity.identity() is not None                  # a lookup still reads it


def test_elsewhere_every_use_looks_again(monkeypatch, looked):
    monkeypatch.delenv("KBOX_IDENTITY_WATCH", raising=False)
    identity.identity(), identity.identity(), identity._stale_process(), identity._stale_process()
    assert looked == {"identity": 2, "stale": 2}


def test_the_images_say_they_are_sealed():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for path in ("studio/cloud/_app_image.py", "studio/kernelbox/python/kernelbox/modal_shared.py"):
        assert '"KBOX_IDENTITY_WATCH": "sealed"' in (root / path).read_text(), path
