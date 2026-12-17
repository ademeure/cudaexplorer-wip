"""The hosted studio's start-up tutorial offer (studio/cloud/_app_image.py offer_tutorials): a workspace
that took the tutorial set before gets its updates, and a new one, which starts with the gallery,
is offered nothing, so its start builds nothing extra. No Modal and no serve."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "studio/cloud"))

import _app_image  # noqa: E402


def test_only_a_store_with_the_offer_record_took_the_tutorials(tmp_path):
    assert not _app_image.took_tutorials(str(tmp_path))
    (tmp_path / "data").mkdir()
    assert not _app_image.took_tutorials(str(tmp_path))
    (tmp_path / "data/tutorials_offered.json").write_text(json.dumps({"schema": "tutorial-offered@1"}))
    assert _app_image.took_tutorials(str(tmp_path))


def test_a_new_workspace_is_offered_nothing(tmp_path, monkeypatch):
    app = SimpleNamespace(STATE=str(tmp_path), tutorial_set=lambda: None,
                          took_tutorials=_app_image.took_tutorials)
    monkeypatch.setitem(sys.modules, "app", app)
    dep = SimpleNamespace(restart=None, boot={"t0": 0.0})
    rep = _app_image._AppImageMixin.offer_tutorials(dep)
    assert "never took the tutorial set" in rep["skipped"]
    assert dep.boot["tutorials"]["skipped"] == rep["skipped"]


def test_the_offer_starts_after_the_door():
    text = (ROOT / "studio/cloud/_app_control.py").read_text()
    door = text.index("self._serve_frontdoor(self.actor_key)")
    assert text.index('target=self.offer_tutorials', door) > door
