"""New kernel from a template whose plan sets [defines]: the plan's values reach the compile and the #NAME rows
only once the plan is saved on a built kernel, so the template is built again between its plans and its patch.
No compiler or GPU: the plan, build and patch steps are recorded instead."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from lineinfo_split.serve import catalog_ops
from lineinfo_split.serve import plan_ops


@pytest.fixture
def steps(monkeypatch):
    sent = []

    def plan(_cfg, body):
        sent.append(("plan", body["function"]))
        return 200, {"saved": True, "path": f"plans/{body['function']}.toml"}

    def patch(_cfg, _name):
        sent.append(("inline_sass", None))
        return {"ok": True, "patch_id": 1}
    monkeypatch.setattr(plan_ops, "_op_plan", plan)
    monkeypatch.setattr(catalog_ops, "_patch_now", patch)
    monkeypatch.setattr(catalog_ops, "_patch_info", lambda out: {"patch_id": out["patch_id"]})
    monkeypatch.setattr(catalog_ops, "block_warnings", lambda out: [])
    return sent


def test_a_template_whose_plan_sets_defines_builds_again_before_its_patch(steps):
    def rebuild():
        steps.append(("recompile", None))
        return 200, {"ok": True, "version_id": "second"}
    refusal, info = catalog_ops._finish_template(SimpleNamespace(), "k", "tutorial_raw_sass", rebuild=rebuild)
    assert refusal is None, refusal
    assert steps == [("plan", "quantize_int8"), ("recompile", None), ("inline_sass", None)]
    assert info["rebuilt"]["version_id"] == "second"


def test_a_failed_second_build_refuses_the_template(steps):
    refusal, _info = catalog_ops._finish_template(SimpleNamespace(), "k", "tutorial_raw_sass",
                                                  rebuild=lambda: (200, {"ok": False, "error": "nvcc failed"}))
    code, reply = refusal
    assert reply["code"] == "template_build" and "nvcc failed" in reply["error"]
    assert ("inline_sass", None) not in steps


def test_a_template_whose_plans_set_no_defines_builds_once(steps):
    def rebuild():
        raise AssertionError("built again")
    refusal, info = catalog_ops._finish_template(SimpleNamespace(), "k", "starter_scoreboards", rebuild=rebuild)
    assert refusal is None, refusal
    assert "rebuilt" not in info and ("recompile", None) not in steps
