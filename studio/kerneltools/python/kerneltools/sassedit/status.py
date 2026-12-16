"""Workspace and project status reports and the `status` verbs."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from kerneltools.sassedit import session as _session

from kerneltools.sassedit import common as _common


def _workspace_kernel_quick_status(
    dump_dir: Path, key: tuple[str, str], kernel: dict, row: dict[str, object],
) -> dict[str, object] | None:
    recorded_sass_sha = row.get("sass_sha256")
    if not isinstance(recorded_sass_sha, str):
        return None
    bin_rel = PurePosixPath(str(row["bin"]))
    sass_rel = PurePosixPath(str(row["sass"]))
    bin_path = dump_dir.joinpath(*bin_rel.parts)
    sass_path = dump_dir.joinpath(*sass_rel.parts)
    if not sass_path.exists():
        raise ValueError(f"{sass_path}: missing workspace SASS source")
    if not bin_path.exists():
        raise ValueError(f"{bin_path}: missing workspace kernel bin")
    if _tools._sha256_file(sass_path) != recorded_sass_sha:
        return None

    original_sha = str(row["bin_sha256"])
    bin_ck, current_bytes = _files._cached_file(bin_path)
    current_sha = bin_ck[2]
    current_matches_source = current_sha == original_sha
    source_len = int(kernel["orig_len"])
    return {
        "id": f"{key[0]}:{key[1]}", "cubin_dir": key[0], "kernel": key[1], "bin": str(bin_rel),
        "sass": str(sass_rel),
        "status": "clean" if current_matches_source else "source-bin-diverged",
        "changed": not current_matches_source, "size_delta": source_len - len(current_bytes),
        "current_sha256": current_sha, "workspace_source_sha256": original_sha,
        "assembled_sha256": original_sha,
        "current_bin_matches_workspace_source": current_matches_source, "workspace_skipped": False,
    }


def _workspace_source_changed(dump_dir: Path, row: dict[str, object]) -> bool | None:
    recorded_sass_sha = row.get("sass_sha256")
    if not isinstance(recorded_sass_sha, str):
        return None
    sass_rel = PurePosixPath(str(row["sass"]))
    sass_path = dump_dir.joinpath(*sass_rel.parts)
    if not sass_path.exists():
        raise ValueError(f"{sass_path}: missing workspace SASS source")
    return _tools._sha256_file(sass_path) != recorded_sass_sha


def _workspace_human_view_status(
    dump_dir: Path, row: dict[str, object], *, source_changed: bool | None,
) -> dict[str, object]:
    human_value = row.get("human_sass")
    if not isinstance(human_value, str) or not human_value:
        return {}

    human_rel = PurePosixPath(human_value)
    human_path = dump_dir.joinpath(*human_rel.parts)
    out: dict[str, object] = {"human_sass": str(human_rel), "human_view_source_changed": source_changed}
    recorded_sha = row.get("human_sass_sha256")
    if isinstance(recorded_sha, str):
        out["human_sass_sha256"] = recorded_sha

    if not human_path.exists():
        return {
            **out, "human_view_status": "missing", "human_view_conflict": False,
            "human_view_stale": False, "human_view_missing": True,
        }

    current_sha = _tools._sha256_file(human_path)
    out["human_sass_current_sha256"] = current_sha
    if not isinstance(recorded_sha, str):
        return {
            **out, "human_view_status": "untracked", "human_view_conflict": False,
            "human_view_stale": False, "human_view_missing": False,
        }

    if source_changed is True:
        sass_rel = PurePosixPath(str(row["sass"]))
        sass_path = dump_dir.joinpath(*sass_rel.parts)
        expected_sha = _text._human_text_sha_from_qrc_text(sass_path)
        out["human_sass_expected_sha256"] = expected_sha
        if current_sha == expected_sha:
            status = "current"
            conflict = False
            stale = False
        elif current_sha == recorded_sha:
            status = "stale"
            conflict = False
            stale = True
        else:
            status = "diverged"
            conflict = True
            stale = False
    elif current_sha == recorded_sha:
        status = "current"
        conflict = False
        stale = False
    else:
        status = "changed-unapplied"
        conflict = True
        stale = False

    return {
        **out, "human_view_status": status, "human_view_conflict": conflict,
        "human_view_stale": stale, "human_view_missing": False,
    }


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _workspace_human_view_conflict_rows(dump_dir: Path) -> list[dict[str, object]]:
    workspace_path = dump_dir / _common.WORKSPACE_MANIFEST_NAME
    if not workspace_path.exists():
        return []
    workspace = _workspace._load_workspace_manifest(dump_dir)
    rows: list[dict[str, object]] = []
    for row in workspace.get("kernels", []):
        if not isinstance(row, dict):
            continue
        kernel_id = f"{row.get('cubin_dir')}:{row.get('kernel')}"
        source_changed = _workspace_source_changed(dump_dir, row)
        status = _workspace_human_view_status(dump_dir, row, source_changed=source_changed)
        if not status.get("human_view_conflict"):
            continue
        rows.append(
            {
                "id": kernel_id, "human_sass": status.get("human_sass"),
                "human_view_status": status.get("human_view_status"),
            }
        )
    return rows


def _reject_workspace_human_view_conflicts(dump_dir: Path, *, action: str) -> None:
    conflicts = _workspace_human_view_conflict_rows(dump_dir)
    if not conflicts:
        return
    details = ", ".join(
        f"{row['id']} ({row.get('human_sass')}, {row.get('human_view_status')})"
        for row in conflicts
    )
    raise ValueError(
        f"{dump_dir}: changed human SASS view(s) would be ignored by {action}: {details}. "
        "Run dehumanize-text to update the .sass.jsonl source, or discard/regenerate the .hsass file."
    )


_WS_STATUS_IR_FIELDS = (
    "changed", "current_bin_matches_workspace_source", "cubin_dir", "kernel",
    "bin", "sass", "size_delta", "current_sha256", "workspace_source_sha256",
    "assembled_sha256")


def _ws_status_ir_key(dump_dir: Path, key: tuple[str, str],
                      workspace_row: dict, cubin_rec: dict,
                      kernel_rec: dict):
    """Every input the status-only IR reads, so a hit replays an identical computation; None when a file
    is missing."""
    try:
        sass_ck = _files._cached_file(
            dump_dir.joinpath(*PurePosixPath(str(workspace_row["sass"])).parts))[0]
        bin_ck = _files._cached_file(
            dump_dir.joinpath(*PurePosixPath(str(workspace_row["bin"])).parts))[0]
        cubin_ck = _files._cached_file(dump_dir / key[0] / "cubin.cubin")[0]
    except OSError:
        return None
    return (
        "ws_status_ir", sass_ck[2], bin_ck[2], cubin_ck[2],
        _project._fnv1a_hex(json.dumps(workspace_row, sort_keys=True).encode()),
        _project._fnv1a_hex(json.dumps(cubin_rec, sort_keys=True).encode()),
        _project._fnv1a_hex(json.dumps(kernel_rec, sort_keys=True).encode()),
        _session.material_sm(), _asm._oracle_verify_enabled())


def _project_workspace_status_rows(dump_dir: Path, change_report: dict[str, object]) -> dict[str, object]:
    workspace_path = dump_dir / _common.WORKSPACE_MANIFEST_NAME
    if not workspace_path.exists():
        return {
            "workspace_present": False, "workspace": None, "workspace_rows": [],
            "workspace_needs_assembly": [], "workspace_staged": [],
            "workspace_skipped_whole_cubin": [], "workspace_conflicts": [],
            "workspace_human_view_conflicts": [], "workspace_stale_human_views": [],
            "workspace_missing_human_views": [],
        }

    manifest = _project._load_dump_manifest(dump_dir)
    workspace = _workspace._load_workspace_manifest(dump_dir)
    manifest_by_key, workspace_by_key = _workspace._matched_workspace_keys(dump_dir, manifest, workspace)

    replaced_dirs = {str(item) for item in change_report.get("changed_cubins", [])}
    rows: list[dict[str, object]] = []
    needs_assembly: list[str] = []
    staged: list[str] = []
    skipped: list[str] = []
    conflicts: list[str] = []
    human_conflicts: list[str] = []
    stale_human_views: list[str] = []
    missing_human_views: list[str] = []
    for key in sorted(workspace_by_key):
        kernel_id = f"{key[0]}:{key[1]}"
        workspace_row = workspace_by_key[key]
        source_changed = _workspace_source_changed(dump_dir, workspace_row)
        human_status = _workspace_human_view_status(
            dump_dir, workspace_row, source_changed=source_changed,
        )
        if human_status.get("human_view_conflict"):
            _append_unique(human_conflicts, kernel_id)
            _append_unique(conflicts, kernel_id)
        if human_status.get("human_view_stale"):
            _append_unique(stale_human_views, kernel_id)
        if human_status.get("human_view_missing"):
            _append_unique(missing_human_views, kernel_id)

        if key[0] in replaced_dirs:
            sass_rel = PurePosixPath(str(workspace_row["sass"]))
            bin_rel = PurePosixPath(str(workspace_row["bin"]))
            rows.append(
                {
                    "id": kernel_id, "cubin_dir": key[0], "kernel": key[1], "bin": str(bin_rel),
                    "sass": str(sass_rel), "status": "whole-cubin-replaced", "changed": False,
                    "current_bin_matches_workspace_source": False, "workspace_skipped": True,
                    **human_status,
                }
            )
            skipped.append(kernel_id)
            continue

        quick_status = _workspace_kernel_quick_status(
            dump_dir, key, manifest_by_key[key][1], workspace_row,
        )
        if quick_status is not None:
            status = str(quick_status["status"])
            if status == "needs-assembly":
                needs_assembly.append(kernel_id)
            elif status == "staged":
                staged.append(kernel_id)
            elif status == "source-bin-diverged":
                _append_unique(conflicts, kernel_id)
            rows.append({**quick_status, **human_status})
            continue

        # the IR's status projection is keyed on everything it reads, so per-op scans reuse it
        ir_key = _ws_status_ir_key(
            dump_dir, key, workspace_row,
            manifest_by_key[key][0], manifest_by_key[key][1])
        hit = _files._derived_get(ir_key) if ir_key is not None else None
        if hit is not None:
            ir = dict(hit)
        else:
            ir = _workspace._workspace_kernel_ir(
                dump_dir, manifest_by_key[key][0], manifest_by_key[key][1], workspace_row,
                include_instructions=False,
            )
            if ir_key is not None:
                _files._derived_put(ir_key, {f: ir[f] for f in _WS_STATUS_IR_FIELDS})
        changed = bool(ir["changed"])
        current_matches_source = bool(ir["current_bin_matches_workspace_source"])
        if changed and current_matches_source:
            status = "needs-assembly"
            needs_assembly.append(kernel_id)
        elif not changed and current_matches_source:
            status = "clean"
        elif not changed and not current_matches_source:
            status = "staged"
            staged.append(kernel_id)
        else:
            status = "source-bin-diverged"
            _append_unique(conflicts, kernel_id)
        rows.append(
            {
                "id": kernel_id, "cubin_dir": ir["cubin_dir"], "kernel": ir["kernel"],
                "bin": ir["bin"], "sass": ir["sass"], "status": status, "changed": changed,
                "size_delta": ir["size_delta"], "current_sha256": ir["current_sha256"],
                "workspace_source_sha256": ir["workspace_source_sha256"],
                "assembled_sha256": ir["assembled_sha256"],
                "current_bin_matches_workspace_source": current_matches_source,
                "workspace_skipped": False, **human_status,
            }
        )

    return {
        "workspace_present": True, "workspace": str(workspace_path), "workspace_rows": rows,
        "workspace_needs_assembly": needs_assembly, "workspace_staged": staged,
        "workspace_skipped_whole_cubin": skipped, "workspace_conflicts": conflicts,
        "workspace_human_view_conflicts": human_conflicts,
        "workspace_stale_human_views": stale_human_views,
        "workspace_missing_human_views": missing_human_views,
    }


def _project_status_report(
    dump_dir: Path, args: argparse.Namespace, *, timer: _common._PhaseTimer | None = None,
    recorded_dump_dir: Path | None = None,
) -> dict[str, object]:
    timer = timer or _common._PhaseTimer(False)
    shown_dump_dir = recorded_dump_dir or dump_dir
    with timer.phase("session-preflight"):
        _project._run_session_preflight(args, dump_dir)
    with timer.phase("dump-preflight"):
        _changes._run_dump_preflight(args, dump_dir)
    with timer.phase("manifest-check"):
        _project._verify_manifest_expectations(dump_dir, args, emit=not bool(args.json))
    with timer.phase("change-report"):
        change_report = _changes._dump_change_report(dump_dir, force=bool(args.force))
    change_report = {**change_report, "dump_dir": str(shown_dump_dir)}
    with timer.phase("change-expectations"):
        _changes._verify_change_expectations(change_report, args, emit=False)
    with timer.phase("workspace-status"):
        workspace = _project_workspace_status_rows(dump_dir, change_report)
    if recorded_dump_dir is not None and workspace.get("workspace_present"):
        workspace = {**workspace, "workspace": str(shown_dump_dir / _common.WORKSPACE_MANIFEST_NAME)}
    with timer.phase("bundle-fingerprint"):
        bundle_fingerprint = _project._project_bundle_fingerprint(dump_dir)
    return _project_status_payload(
        shown_dump_dir=shown_dump_dir, change_report=change_report, workspace=workspace,
        bundle_fingerprint=bundle_fingerprint,
    )


def _project_status_payload(
    *, shown_dump_dir: Path, change_report: dict[str, object], workspace: dict[str, object],
    bundle_fingerprint: dict[str, object],
) -> dict[str, object]:
    conflicts = list(workspace["workspace_conflicts"])
    return {
        "format": "qrc-project-status-v1",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dump_dir": str(shown_dump_dir), "bundle_fingerprint": bundle_fingerprint,
        "ready_to_apply": not conflicts, "conflict_count": len(conflicts), "conflicts": conflicts,
        "changed_cubins": change_report["changed_cubins"],
        "changed_kernels": change_report["changed_kernels"],
        "change_count": change_report["change_count"], "change_rows": change_report["rows"],
        **workspace,
    }


_PROJECT_STATUS_TRANSIENT_KEYS = {"stored_reports", "workflow_lock", "written_files", "timings"}


def _project_status_for_plan(report: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in report.items() if key not in _PROJECT_STATUS_TRANSIENT_KEYS}


def _change_report_from_project_status(report: dict[str, object]) -> dict[str, object]:
    return {
        "dump_dir": report["dump_dir"], "changed_cubins": report["changed_cubins"],
        "changed_kernels": report["changed_kernels"], "change_count": report["change_count"],
        "rows": report["change_rows"],
    }


def _project_report_default_args() -> argparse.Namespace:
    return argparse.Namespace(
        json=True, force=False, expect_cubins=None, expect_kernels=None, expect_kernel_names=None,
        fail_if_empty=False, expect_changed_cubins=None, expect_changed_kernels=None,
        expect_redump_cubin=[], expect_redump_kernel=[], require_session_match=False,
        skip_map_identity_check=False, skip_map_syntax_check=False,
        skip_indirect_branch_safety_check=False,
    )


_PROJECT_REPORT_REFRESH_ARG_NAMES = (
    "force", "require_session_match", "skip_map_identity_check", "skip_map_syntax_check",
    "skip_indirect_branch_safety_check",
)


def _project_report_refresh_args(args: argparse.Namespace | None = None) -> argparse.Namespace:
    report_args = _project_report_default_args()
    if args is None:
        return report_args
    for name in _PROJECT_REPORT_REFRESH_ARG_NAMES:
        if hasattr(args, name):
            setattr(report_args, name, getattr(args, name))
    return report_args


def _write_project_bundle_reports(
    dump_dir: Path, args: argparse.Namespace | None = None, *,
    status_report: dict[str, object] | None = None, plan_report: dict[str, object] | None = None,
    recorded_dump_dir: Path | None = None, timer: _common._PhaseTimer | None = None,
) -> list[str]:
    timer = timer or _common._PhaseTimer(False)
    report_args = args if args is not None else _project_report_default_args()
    if status_report is None:
        status_report = _project_status_report(
            dump_dir, report_args, timer=timer, recorded_dump_dir=recorded_dump_dir,
        )
    if plan_report is None:
        plan_args = _project_report_refresh_args(report_args)
        plan_report = _redump._project_plan_report(
            dump_dir, plan_args, [], [], timer=timer, recorded_dump_dir=recorded_dump_dir,
            initial_status_report=_project_status_for_plan(status_report),
        )

    status_path = dump_dir / _common.PROJECT_STATUS_NAME
    plan_path = dump_dir / _common.PROJECT_PLAN_NAME
    stored_status_report = dict(status_report)
    stored_status_report.pop("stored_reports", None)
    status_path.write_text(json.dumps(stored_status_report, indent=2, sort_keys=True) + "\n")
    plan_path.write_text(json.dumps(plan_report, indent=2, sort_keys=True) + "\n")
    _workspace._write_project_guide(dump_dir, recorded_dump_dir=recorded_dump_dir)
    return [_common.PROJECT_STATUS_NAME, _common.PROJECT_PLAN_NAME]


def _attach_stored_report_status(dump_dir: Path, report: dict[str, object]) -> None:
    fingerprint = report.get("bundle_fingerprint")
    if not isinstance(fingerprint, dict):
        fingerprint = _project._project_bundle_fingerprint(dump_dir)
        report["bundle_fingerprint"] = fingerprint
    report["stored_reports"] = _project._project_report_file_status(dump_dir, fingerprint)


def _project_report_file_status_text(status: object) -> str:
    if not isinstance(status, dict):
        return "unknown"
    if status.get("all_fresh"):
        return "fresh"
    stale = ",".join(str(item) for item in status.get("stale", [])) or "-"
    missing = ",".join(str(item) for item in status.get("missing", [])) or "-"
    return f"stale={stale}; missing={missing}; run status --write-files"


def _workflow_lock_status_text(status: object) -> str:
    if not isinstance(status, dict):
        return "unknown"
    state = str(status.get("status", "unknown"))
    if state == "matches-current":
        return "matches-current"
    if state == "mismatch":
        return f"mismatch={status.get('mismatch_count', '?')}; run session-info"
    if state == "missing":
        return "missing; re-dump with current python -m kernelbox.sass_workflow"
    if state == "malformed":
        return "malformed; run session-info"
    return state


def cmd_project_status(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    timer = _common._timer_from_args(args)
    try:
        report = _project_status_report(dump_dir, args, timer=timer)
        with timer.phase("workflow-lock-status"):
            report["workflow_lock"] = _project._workflow_lock_status_report(dump_dir)
        written_reports: list[str] = []
        written_files: list[str] = []
        _attach_stored_report_status(dump_dir, report)
        if getattr(args, "write_files", False):
            written_reports = _write_project_bundle_reports(dump_dir, args, status_report=report, timer=timer)
            written_files.extend(written_reports)
            written_files.append(_common.PROJECT_GUIDE_NAME)
            _attach_stored_report_status(dump_dir, report)
            report["written_files"] = written_files
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    _common._attach_timings(report, args, timer)
    if args.json:
        _common.emit_json(report, indent=2, sort_keys=True)
        return 0
    changed_cubins = ",".join(str(item) for item in report["changed_cubins"]) or "-"
    changed_kernels = ",".join(str(item) for item in report["changed_kernels"]) or "-"
    _session.emit(f"project status: {'ready' if report['ready_to_apply'] else 'conflicts'}")
    _session.emit(f"changed cubins: {changed_cubins}")
    _session.emit(f"changed kernels: {changed_kernels}")
    _session.emit(f"project reports: {_project_report_file_status_text(report.get('stored_reports'))}")
    _session.emit(f"workflow lock: {_workflow_lock_status_text(report.get('workflow_lock'))}")
    if not report["workspace_present"]:
        _session.emit("workspace SASS: not present")
    else:
        _session.emit(
            "workspace SASS: "
            f"needs_assembly={','.join(report['workspace_needs_assembly']) or '-'}; "
            f"staged={','.join(report['workspace_staged']) or '-'}; "
            f"skipped_whole_cubin={','.join(report['workspace_skipped_whole_cubin']) or '-'}; "
            f"conflicts={','.join(report['workspace_conflicts']) or '-'}"
        )
        _session.emit(
            "human views: "
            f"conflicts={','.join(report['workspace_human_view_conflicts']) or '-'}; "
            f"stale={','.join(report['workspace_stale_human_views']) or '-'}; "
            f"missing={','.join(report['workspace_missing_human_views']) or '-'}"
        )
    if written_reports:
        _session.emit(f"wrote project reports: {', '.join(written_reports)}")
    if _common.PROJECT_GUIDE_NAME in written_files:
        _session.emit(f"wrote project guide: {_common.PROJECT_GUIDE_NAME}")
    _common._print_timings(args, timer)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Report bundle status; --verify runs the read-only workspace verification instead."""
    if getattr(args, "verify", False):
        if getattr(args, "write_files", False):
            return _session.refuse("error: status --verify does not write project report files; rerun status without --verify", rc=1, file=sys.stderr)
        return _plan.cmd_verify_workspace(args)
    return cmd_project_status(args)


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
from kerneltools.sassedit import plan as _plan  # noqa: E402
from kerneltools.sassedit import redump as _redump  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
