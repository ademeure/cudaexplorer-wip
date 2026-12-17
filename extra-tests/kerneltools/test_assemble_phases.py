"""An apply's assemble-kernels phase is split into the steps of each kernel's plan, timed in the caller's
timer as assemble-kernels.<step> phases, which KernelScope reads as its apply_phases rows. Here assemble-all
(plan._workspace_assemble_plan) and apply-project (redump._project_workspace_assemble_plan) each plan one
kernel whose workspace source does not read: the plan refuses, and its read step is still a phase of the
caller's timer."""
from __future__ import annotations

import pytest

from kerneltools.sassedit import changes, common, jsonl, plan, project, redump, status, workspace
from kerneltools.sassedit import session as _session
from kerneltools.sassedit.api import VerbResult


def _assemble_all(dump_dir, timer):
    plan._workspace_assemble_plan(dump_dir, force=True, timer=timer)


def _apply_project(dump_dir, timer):
    status_report = {"workspace_present": True, "workspace_rows": [{"id": "c:k", "status": "needs-assembly"}]}
    redump._project_workspace_assemble_plan(dump_dir, status_report, force=True, timer=timer)


@pytest.mark.parametrize("run, outer", [(_assemble_all, "assemble-all.assemble-kernels"),
                                        (_apply_project, "project-workspace-assemble.assemble-kernels")])
def test_a_kernel_plans_steps_are_phases_of_the_callers_timer(tmp_path, monkeypatch, run, outer):
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "k.sass.jsonl").write_text("{}\n")
    (tmp_path / "c" / "k.bin").write_bytes(bytes(16))
    row = {"cubin_dir": "c", "kernel": "k", "sass": "c/k.sass.jsonl", "bin": "c/k.bin", "bin_sha256": "-"}
    # the dump's manifests and checks around the plan, which this test does not build
    monkeypatch.setattr(project, "_load_dump_manifest",
                        lambda dump_dir: {"cubins": [{"dir": "c", "sm": 120, "kernels": [{"name": "k"}]}]})
    monkeypatch.setattr(workspace, "_load_workspace_manifest", lambda dump_dir: {"kernels": [row]})
    monkeypatch.setattr(status, "_reject_workspace_human_view_conflicts", lambda dump_dir, action: None)
    monkeypatch.setattr(project, "_validate_manifest_input_current", lambda dump_dir: None)
    monkeypatch.setattr(changes, "_dump_change_report", lambda dump_dir: {"rows": []})
    monkeypatch.setattr(project, "_reject_kernel_level_access_to_replaced_cubin", lambda *a, **k: None)

    def unreadable(path):
        raise ValueError(f"{path}: not a workspace source")
    monkeypatch.setattr(jsonl, "_read_text_program_with_meta", unreadable)
    timer = common._PhaseTimer(True)
    with _session.operation(VerbResult(argv=[], rc=0)), pytest.raises(ValueError, match="not a workspace source"):
        run(tmp_path, timer)
    assert [p["name"] for p in timer.phases][-2:] == ["assemble-kernels.read", outer]
