"""Redump expectations and the project plan."""
from __future__ import annotations

from kerneltools.sassedit import session as _session

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from kerneltools.sassedit import common as _common
from kerneltools.sassedit import sched as _sched


def parse_cubin_expectations(values: list[str] | None) -> list[tuple[str, Path, bytes]]:
    expectations: list[tuple[str, Path, bytes]] = []
    seen: set[str] = set()
    for raw in values or []:
        if "=" not in raw:
            raise ValueError("--expect-redump-cubin must be CUBIN_DIR=PATH")
        cubin_dir_raw, path_raw = raw.split("=", 1)
        cubin_dir = _project._safe_cli_component(cubin_dir_raw, "--expect-redump-cubin")
        if cubin_dir in seen:
            raise ValueError(f"--expect-redump-cubin repeats cubin directory {cubin_dir!r}")
        seen.add(cubin_dir)
        if not path_raw:
            raise ValueError("--expect-redump-cubin needs a non-empty expected cubin path")
        expected_path = Path(path_raw)
        if not expected_path.is_file():
            raise ValueError(f"{expected_path}: expected redump cubin file is missing")
        expectations.append((cubin_dir, expected_path, expected_path.read_bytes()))
    return expectations


def parse_kernel_expectations(
    values: list[str] | None,
) -> list[tuple[str | None, str, Path, bytes]]:
    expectations: list[tuple[str | None, str, Path, bytes]] = []
    seen: set[tuple[str | None, str]] = set()
    for raw in values or []:
        if "=" not in raw:
            raise ValueError("--expect-redump-kernel must be KERNEL=PATH or CUBIN_DIR:KERNEL=PATH")
        selector, path_raw = raw.split("=", 1)
        if ":" in selector:
            cubin_dir_raw, kernel = selector.split(":", 1)
            cubin_dir: str | None = _project._safe_cli_component(cubin_dir_raw, "--expect-redump-kernel")
        else:
            cubin_dir = None
            kernel = selector
        if not kernel:
            raise ValueError("--expect-redump-kernel needs a non-empty kernel name")
        key = (cubin_dir, kernel)
        if key in seen:
            scope = f"{cubin_dir}:" if cubin_dir is not None else ""
            raise ValueError(f"--expect-redump-kernel repeats {scope}{kernel}")
        seen.add(key)
        if not path_raw:
            raise ValueError("--expect-redump-kernel needs a non-empty expected kernel path")
        expected_path = Path(path_raw)
        if not expected_path.is_file():
            raise ValueError(f"{expected_path}: expected redump kernel file is missing")
        expected = expected_path.read_bytes()
        if len(expected) % 16:
            raise ValueError(f"{expected_path}: expected redump kernel size is not a multiple of 16")
        expectations.append((cubin_dir, kernel, expected_path, expected))
    return expectations


def _redump_kernel_expectations(
    dump_dir: Path, report: dict[str, object], keep: Callable[[dict], bool],
) -> list[tuple[str | None, str, Path, bytes]]:
    """(cubin_dir, kernel, bin_path, expected_bytes) of the rows ``keep`` selects (status and change
    reports flag them differently)."""
    expectations: list[tuple[str | None, str, Path, bytes]] = []
    rows = report.get("rows")
    if not isinstance(rows, list):
        return expectations
    for row in rows:
        if not isinstance(row, dict) or not keep(row):
            continue
        cubin_dir = str(row["cubin_dir"])
        kernel = str(row["kernel"])
        bin_rel = PurePosixPath(str(row["bin"]))
        bin_path = dump_dir.joinpath(*bin_rel.parts)
        expectations.append((cubin_dir, kernel, bin_path, bin_path.read_bytes()))
    return expectations


def _change_report_redump_kernel_expectations(
    dump_dir: Path,
    change_report: dict[str, object],
) -> list[tuple[str | None, str, Path, bytes]]:
    return _redump_kernel_expectations(dump_dir, change_report, lambda row: row.get("kind") == "kernel")


def _change_report_redump_cubin_expectations(
    dump_dir: Path,
    change_report: dict[str, object],
) -> list[tuple[str, Path, bytes]]:
    expectations: list[tuple[str, Path, bytes]] = []
    rows = change_report.get("rows")
    if not isinstance(rows, list):
        return expectations
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") != "cubin":
            continue
        cubin_dir = str(row["cubin_dir"])
        cubin_path = dump_dir / cubin_dir / "cubin.cubin"
        expectations.append((cubin_dir, cubin_path, cubin_path.read_bytes()))
    return expectations


def _merge_redump_cubin_expectations(
    explicit: list[tuple[str, Path, bytes]],
    automatic: list[tuple[str, Path, bytes]],
) -> list[tuple[str, Path, bytes]]:
    out = list(explicit)
    seen = {cubin_dir for cubin_dir, _path, _expected in out}
    for item in automatic:
        cubin_dir = item[0]
        if cubin_dir in seen:
            continue
        out.append(item)
        seen.add(cubin_dir)
    return out


def _merge_redump_kernel_expectations(
    explicit: list[tuple[str | None, str, Path, bytes]],
    automatic: list[tuple[str | None, str, Path, bytes]],
) -> list[tuple[str | None, str, Path, bytes]]:
    out = list(explicit)
    seen = {(cubin_dir, kernel) for cubin_dir, kernel, _path, _expected in out}
    seen_unqualified = {kernel for cubin_dir, kernel, _path, _expected in out if cubin_dir is None}
    for item in automatic:
        cubin_dir, kernel, _path, _expected = item
        if (cubin_dir, kernel) in seen or kernel in seen_unqualified:
            continue
        out.append(item)
        seen.add((cubin_dir, kernel))
    return out


def _explicit_redump_cubin_plan_rows(expectations: list[tuple[str, Path, bytes]]) -> list[dict[str, object]]:
    return [
        {
            "cubin_dir": cubin_dir, "path": str(path), "size": len(expected),
            "sha256": _tools._sha256_bytes(expected),
        }
        for cubin_dir, path, expected in expectations
    ]


def _explicit_redump_kernel_plan_rows(
    expectations: list[tuple[str | None, str, Path, bytes]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cubin_dir, kernel, path, expected in expectations:
        row = {
            "selector": f"{cubin_dir}:{kernel}" if cubin_dir is not None else kernel,
            "kernel": kernel, "path": str(path), "size": len(expected),
            "sha256": _tools._sha256_bytes(expected),
        }
        if cubin_dir is not None:
            row["cubin_dir"] = cubin_dir
        rows.append(row)
    return rows


def _automatic_redump_cubin_plan_rows(
    change_report: dict[str, object],
    explicit: list[tuple[str, Path, bytes]],
) -> list[dict[str, object]]:
    explicit_dirs = {cubin_dir for cubin_dir, _path, _expected in explicit}
    rows: list[dict[str, object]] = []
    for row in change_report.get("rows", []):
        if not isinstance(row, dict) or row.get("kind") != "cubin":
            continue
        cubin_dir = str(row["cubin_dir"])
        if cubin_dir in explicit_dirs:
            continue
        rows.append(
            {
                "cubin_dir": cubin_dir, "path": f"{cubin_dir}/cubin.cubin",
                "size": row["current_size"], "sha256": row["current_sha256"],
            }
        )
    return rows


def _automatic_redump_kernel_plan_rows(
    change_report: dict[str, object],
    explicit: list[tuple[str | None, str, Path, bytes]],
) -> list[dict[str, object]]:
    explicit_keys = {(cubin_dir, kernel) for cubin_dir, kernel, _path, _expected in explicit}
    explicit_unqualified = {kernel for cubin_dir, kernel, _path, _expected in explicit if cubin_dir is None}
    rows: list[dict[str, object]] = []
    for row in change_report.get("rows", []):
        if not isinstance(row, dict) or row.get("kind") != "kernel":
            continue
        cubin_dir = str(row["cubin_dir"])
        kernel = str(row["kernel"])
        if (cubin_dir, kernel) in explicit_keys or kernel in explicit_unqualified:
            continue
        rows.append(
            {
                "selector": f"{cubin_dir}:{kernel}", "cubin_dir": cubin_dir, "kernel": kernel,
                "path": row["bin"], "size": row["current_size"], "sha256": row["current_sha256"],
            }
        )
    return rows


def _redump_verification_plan(
    change_report: dict[str, object], explicit_cubins: list[tuple[str, Path, bytes]],
    explicit_kernels: list[tuple[str | None, str, Path, bytes]],
) -> dict[str, object]:
    explicit_cubin_rows = _explicit_redump_cubin_plan_rows(explicit_cubins)
    explicit_kernel_rows = _explicit_redump_kernel_plan_rows(explicit_kernels)
    automatic_cubin_rows = _automatic_redump_cubin_plan_rows(change_report, explicit_cubins)
    automatic_kernel_rows = _automatic_redump_kernel_plan_rows(change_report, explicit_kernels)
    return {
        "explicit_cubins": explicit_cubin_rows, "explicit_kernels": explicit_kernel_rows,
        "automatic_cubins": automatic_cubin_rows, "automatic_kernels": automatic_kernel_rows,
        "cubin_count": len(explicit_cubin_rows) + len(automatic_cubin_rows),
        "kernel_count": len(explicit_kernel_rows) + len(automatic_kernel_rows),
    }


def _project_workspace_assemble_plan(
    dump_dir: Path, status_report: dict[str, object], *, force: bool, strict_defuse: bool = False,
    timer: _common._PhaseTimer | None = None, sched_tiers: tuple[str, ...] | None = None,
    sched_mode: str = _sched.DEFAULT_SCHED_MODE, sched_prune_stale: bool = False,
    sched_merge_opt: bool = False, sched_vouch_inserted_windows: bool = False,
    sched_waive_pristine: bool = False, sched_waive_pristine_floors: bool = False,
    sched_accept_pristine_pairs: bool = False, sched_force_unproven: bool = False,
    sched_freed_stall_floor: bool = False, sched_kept_words: bool = True,
    sched_inserted_stores_private: bool = False, sched_allow_fence_reorder: bool = False,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    timer = timer or _common._PhaseTimer(False)
    if not status_report.get("workspace_present"):
        return {
            "dump_dir": str(dump_dir), "assembled_kernel_count": 0, "changed_kernel_count": 0,
            "changed_kernels": [], "rows": [],
        }, []
    conflicts = status_report.get("workspace_conflicts")
    if isinstance(conflicts, list) and conflicts:
        conflict_text = ",".join(str(item) for item in conflicts)
        raise ValueError(
            f"{dump_dir}: workspace source/bin conflicts: {conflict_text} "
            "(the SASS source was edited again after its kernel was already "
            "applied; dump the applied output cubin into a fresh project and "
            "redo the new edit there)")
    with timer.phase("project-workspace-assemble.load-manifests"):
        manifest = _project._load_dump_manifest(dump_dir)
        workspace = _workspace._load_workspace_manifest(dump_dir)
    manifest_by_key = _workspace._manifest_kernel_rows_by_key(manifest)
    workspace_by_key = _workspace._workspace_rows_by_kernel(workspace)
    by_id = {
        str(row["id"]): row
        for row in status_report.get("workspace_rows", [])
        if isinstance(row, dict)
    }

    selected = {key for key in workspace_by_key
                if by_id.get(f"{key[0]}:{key[1]}", {}).get("status") == "needs-assembly"}
    with timer.phase("project-workspace-assemble.assemble-kernels"):
        return _plan._assemble_workspace_rows(
            dump_dir, manifest_by_key, workspace_by_key,
            force=force, action="apply-project", selected=selected,
            require_changed=True, strict_defuse=strict_defuse,
            sched_tiers=sched_tiers, sched_mode=sched_mode,
            sched_prune_stale=sched_prune_stale,
            sched_merge_opt=sched_merge_opt,
            sched_vouch_inserted_windows=sched_vouch_inserted_windows,
            sched_waive_pristine=sched_waive_pristine,
            sched_waive_pristine_floors=sched_waive_pristine_floors,
            sched_accept_pristine_pairs=sched_accept_pristine_pairs,
            sched_force_unproven=sched_force_unproven,
            sched_freed_stall_floor=sched_freed_stall_floor, sched_kept_words=sched_kept_words,
            sched_inserted_stores_private=sched_inserted_stores_private,
            sched_allow_fence_reorder=sched_allow_fence_reorder, timer=timer)


def _project_final_change_report_from_workspace_pending(
    dump_dir: Path, args: argparse.Namespace, assemble_report: dict[str, object],
    pending: list[dict[str, object]],
) -> dict[str, object]:
    manifest = _project._load_dump_manifest(dump_dir)
    manifest_by_key = _workspace._manifest_kernel_rows_by_key(manifest)
    rows: list[dict[str, object]] = []
    pending_by_bin = {
        item["bin_path"]: item
        for item in pending
        if isinstance(item.get("bin_path"), Path)
    }
    indirect_by_cubin: dict[str, dict[str, list[tuple[int, list[int]]]]] = {}
    for report_row in assemble_report.get("rows", []):
        if not isinstance(report_row, dict):
            continue
        # a kernel whose bin stays but whose source the .reuse phase rewrites is written too, with its map, and the
        # apply's change report lists it for that map, so this projection lists it as well
        code_changed = bool(report_row.get("changed"))
        if not code_changed and not report_row.get("reuse_source_rewrite"):
            continue
        key = (str(report_row["cubin_dir"]), str(report_row["kernel"]))
        cubin, kernel = manifest_by_key[key]
        bin_rel = PurePosixPath(str(report_row["bin"]))
        map_rel = PurePosixPath(str(report_row["map"]))
        bin_path = dump_dir.joinpath(*bin_rel.parts)
        pending_item = pending_by_bin.get(bin_path)
        if pending_item is None:
            raise ValueError(f"{dump_dir}: internal planner error: missing pending bytes for {report_row['id']}")
        bin_bytes = pending_item["bin"]
        map_text = pending_item["map"]
        if not isinstance(bin_bytes, bytes) or not isinstance(map_text, str):
            raise ValueError(f"{dump_dir}: internal planner error: malformed pending bytes/map for {report_row['id']}")
        if (
            not getattr(args, "skip_map_syntax_check", False)
            or not getattr(args, "skip_indirect_branch_safety_check", False)
        ):
            mapping = _changes._parse_map_remap_text(map_text, map_rel.as_posix(), len(bin_bytes), int(kernel["orig_len"]))
            if not getattr(args, "skip_indirect_branch_safety_check", False):
                if key[0] not in indirect_by_cubin:
                    indirect_by_cubin[key[0]] = _project._parse_indirect_branch_targets(dump_dir / key[0] / "cubin.cubin")
                records = indirect_by_cubin[key[0]].get(str(kernel["name"]), [])
                _changes._validate_indirect_branch_mapping_safety(dump_dir / map_rel.as_posix(), mapping, records)
        map_summary = _changes._map_change_summary_from_text(map_text, map_rel.as_posix())
        original_size = int(kernel["orig_len"])
        current_size = len(bin_bytes)
        rows.append(
            {
                "kind": "kernel", "id": f"{key[0]}:{key[1]}", "cubin_idx": cubin["idx"],
                "cubin_dir": key[0], "kernel": key[1], "bin": bin_rel.as_posix(),
                "change": _changes._kernel_change_kind(code_changed, True, map_summary),
                "code_changed": code_changed, "map_present": True, "map": map_summary,
                "original_size": original_size, "current_size": current_size,
                "size_delta": current_size - original_size,
                "original_sha256": report_row["current_sha256"],
                "current_sha256": report_row["assembled_sha256"],
            }
        )
    changed_kernels = [str(row["id"]) for row in rows]
    return {
        "dump_dir": str(dump_dir), "changed_cubins": [], "changed_kernels": changed_kernels,
        "change_count": len(rows), "rows": rows,
    }


def _relativize_projected_paths(value: object, root: Path) -> object:
    if isinstance(value, dict):
        return {key: _relativize_projected_paths(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_relativize_projected_paths(item, root) for item in value]
    if isinstance(value, str):
        path = Path(value)
        if path.is_absolute():
            try:
                return str(path.relative_to(root))
            except ValueError:
                return value
    return value


def _project_plan_payload(
    dump_dir: Path, initial_status_report: dict[str, object], assemble_report: dict[str, object],
    final_change_report: dict[str, object],
    explicit_cubin_expectations: list[tuple[str, Path, bytes]],
    explicit_kernel_expectations: list[tuple[str | None, str, Path, bytes]],
) -> dict[str, object]:
    bundle_fingerprint = initial_status_report.get("bundle_fingerprint")
    dump_dir_text = str(initial_status_report.get("dump_dir", dump_dir))
    return {
        "format": "qrc-project-plan-v1",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dump_dir": dump_dir_text,
        "bundle_fingerprint": bundle_fingerprint,
        "writes_real_dump": False,
        "ready_to_apply": not initial_status_report["conflicts"],
        "blocked_by_conflicts": list(initial_status_report["conflicts"]),
        "initial_project_status": initial_status_report,
        "workspace_assembly": assemble_report,
        "final_change_report": final_change_report,
        "redump_verification": _redump_verification_plan(
            final_change_report, explicit_cubin_expectations, explicit_kernel_expectations,
        ),
    }


def _empty_assemble_report(shown_dump_dir: Path) -> dict[str, object]:
    return {
        "dump_dir": str(shown_dump_dir), "assembled_kernel_count": 0, "changed_kernel_count": 0,
        "changed_kernels": [], "rows": [],
    }


def _project_plan_report(
    dump_dir: Path, args: argparse.Namespace,
    explicit_cubin_expectations: list[tuple[str, Path, bytes]],
    explicit_kernel_expectations: list[tuple[str | None, str, Path, bytes]], *,
    timer: _common._PhaseTimer | None = None, recorded_dump_dir: Path | None = None,
    initial_status_report: dict[str, object] | None = None,
) -> dict[str, object]:
    timer = timer or _common._PhaseTimer(False)
    shown_dump_dir = recorded_dump_dir or dump_dir
    if initial_status_report is None:
        with timer.phase("session-preflight"):
            _project._run_session_preflight(args, dump_dir)
        with timer.phase("dump-preflight"):
            _changes._run_dump_preflight(args, dump_dir)
        with timer.phase("manifest-check"):
            _project._verify_manifest_expectations(dump_dir, args, emit=not bool(args.json))
        with timer.phase("initial-change-report"):
            initial_change_report = _changes._dump_change_report(dump_dir, force=bool(args.force))
        initial_change_report = {**initial_change_report, "dump_dir": str(shown_dump_dir)}
        with timer.phase("workspace-status"):
            workspace_status = _status._project_workspace_status_rows(dump_dir, initial_change_report)
        if recorded_dump_dir is not None and workspace_status.get("workspace_present"):
            workspace_status = {
                **workspace_status,
                "workspace": str(shown_dump_dir / _common.WORKSPACE_MANIFEST_NAME),
            }
        with timer.phase("bundle-fingerprint"):
            bundle_fingerprint = _project._project_bundle_fingerprint(dump_dir)
        initial_status_report = _status._project_status_payload(
            shown_dump_dir=shown_dump_dir, change_report=initial_change_report,
            workspace=workspace_status, bundle_fingerprint=bundle_fingerprint,
        )
    else:
        initial_status_report = _status._project_status_for_plan(initial_status_report)
        initial_change_report = _status._change_report_from_project_status(initial_status_report)

    if (initial_status_report["workspace_conflicts"]
            or not initial_status_report["workspace_needs_assembly"]):
        final_change_report = _relativize_projected_paths(initial_change_report, dump_dir)
        assert isinstance(final_change_report, dict)
        final_change_report = {**final_change_report, "dump_dir": str(shown_dump_dir)}
        assemble_report = _empty_assemble_report(shown_dump_dir)
        with timer.phase("change-expectations"):
            _changes._verify_change_expectations(final_change_report, args, emit=not bool(args.json))
        return _project_plan_payload(
            dump_dir, initial_status_report, assemble_report, final_change_report,
            explicit_cubin_expectations, explicit_kernel_expectations,
        )

    if not initial_change_report.get("rows"):
        assemble_report, pending = _project_workspace_assemble_plan(
            dump_dir, initial_status_report, force=bool(args.force), timer=timer,
            sched_mode=_sched.resolve_mode().mode,
        )
        with timer.phase("planner-final-change-report.fast"):
            final_change_report = _project_final_change_report_from_workspace_pending(
                dump_dir, args, assemble_report, pending,
            )
    else:
        with tempfile.TemporaryDirectory(prefix="qrc_project_plan_") as tmp:
            plan_dump = Path(tmp) / "dump"
            with timer.phase("planner-copy"):
                shutil.copytree(dump_dir, plan_dump)
            temp_status_report = {**initial_status_report, "dump_dir": str(plan_dump)}
            assemble_report, pending = _project_workspace_assemble_plan(
                plan_dump, temp_status_report, force=bool(args.force), timer=timer,
                sched_mode=_sched.resolve_mode().mode,
            )
            with timer.phase("planner-write-workspace-pending"):
                _plan._write_workspace_pending(pending)
            with timer.phase("planner-dump-preflight"):
                _changes._run_dump_preflight(args, plan_dump)
            with timer.phase("planner-final-change-report"):
                final_change_report = _changes._dump_change_report(plan_dump, force=bool(args.force))
            with timer.phase("planner-relativize-paths"):
                final_change_report = _relativize_projected_paths(final_change_report, plan_dump)
            assert isinstance(final_change_report, dict)

    final_change_report = {**final_change_report, "dump_dir": str(shown_dump_dir)}
    assemble_report = {**assemble_report, "dump_dir": str(shown_dump_dir)}
    with timer.phase("change-expectations"):
        _changes._verify_change_expectations(final_change_report, args, emit=not bool(args.json))
    return _project_plan_payload(
        dump_dir, initial_status_report, assemble_report, final_change_report,
        explicit_cubin_expectations, explicit_kernel_expectations,
    )


def _workspace_pending_for_dump_copy(
    pending: list[dict[str, object]], source_root: Path, target_root: Path,
) -> list[dict[str, object]]:
    copied: list[dict[str, object]] = []
    for item in pending:
        bin_path = item.get("bin_path")
        map_path = item.get("map_path")
        if not isinstance(bin_path, Path) or not isinstance(map_path, Path):
            raise ValueError("internal error: workspace pending item has malformed paths")
        try:
            bin_rel = bin_path.relative_to(source_root)
            map_rel = map_path.relative_to(source_root)
        except ValueError as exc:
            raise ValueError(f"internal error: workspace pending path escaped dump root: {bin_path}") from exc
        copied_item = {**item, "bin_path": target_root / bin_rel, "map_path": target_root / map_rel}
        sass_path = item.get("sass_path")
        if isinstance(sass_path, Path):
            try:
                sass_rel = sass_path.relative_to(source_root)
            except ValueError as exc:
                raise ValueError(f"internal error: workspace pending path escaped dump root: {sass_path}") from exc
            copied_item["sass_path"] = target_root / sass_rel
        copied.append(copied_item)
    return copied


def _change_report_surface(report: dict[str, object]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(str(item) for item in report.get("changed_cubins", [])),
        tuple(str(item) for item in report.get("changed_kernels", [])),
    )


def _project_prewrite_change_report(
    dump_dir: Path, args: argparse.Namespace, pending: list[dict[str, object]], *,
    timer: _common._PhaseTimer,
) -> dict[str, object]:
    if not pending:
        with timer.phase("prewrite-final-change-report"):
            final_change_report = _changes._dump_change_report(dump_dir, force=bool(args.force))
        with timer.phase("change-expectations"):
            _changes._verify_change_expectations(final_change_report, args)
        return final_change_report

    with tempfile.TemporaryDirectory(prefix="qrc_apply_project_prewrite_") as tmp:
        projected_dump = Path(tmp) / "dump"
        with timer.phase("prewrite-copy"):
            shutil.copytree(dump_dir, projected_dump)
        with timer.phase("prewrite-write-workspace-pending"):
            _plan._write_workspace_pending(_workspace_pending_for_dump_copy(pending, dump_dir, projected_dump))
        with timer.phase("prewrite-dump-preflight"):
            _changes._run_dump_preflight(args, projected_dump)
        with timer.phase("prewrite-final-change-report"):
            final_change_report = _changes._dump_change_report(projected_dump, force=bool(args.force))
        with timer.phase("prewrite-relativize-paths"):
            final_change_report = _relativize_projected_paths(final_change_report, projected_dump)
        assert isinstance(final_change_report, dict)

    final_change_report = {**final_change_report, "dump_dir": str(dump_dir)}
    with timer.phase("change-expectations"):
        _changes._verify_change_expectations(final_change_report, args)
    return final_change_report


def cmd_project_plan(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    timer = _common._timer_from_args(args)
    try:
        explicit_cubin_expectations = parse_cubin_expectations(args.expect_redump_cubin)
        explicit_kernel_expectations = parse_kernel_expectations(args.expect_redump_kernel)
        report = _project_plan_report(
            dump_dir, args, explicit_cubin_expectations, explicit_kernel_expectations, timer=timer,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    _common._attach_timings(report, args, timer)
    if args.json:
        _common.emit_json(report, indent=2, sort_keys=True)
        return 0
    workspace_assembly = report["workspace_assembly"]
    assert isinstance(workspace_assembly, dict)
    final_change_report = report["final_change_report"]
    assert isinstance(final_change_report, dict)
    redump_plan = report["redump_verification"]
    assert isinstance(redump_plan, dict)
    _session.emit(f"project plan: {'ready' if report['ready_to_apply'] else 'conflicts'}")
    _session.emit(f"would assemble: {workspace_assembly['changed_kernel_count']} workspace source(s)")
    _session.emit(f"final changed cubins: {','.join(final_change_report['changed_cubins']) or '-'}")
    _session.emit(f"final changed kernels: {','.join(final_change_report['changed_kernels']) or '-'}")
    if final_change_report.get("rows"):
        _changes._print_change_report_summary(final_change_report)
        _changes._print_change_rows_table(final_change_report, heading="final change rows:")
    _session.emit(
        "would verify redump: "
        f"{redump_plan['cubin_count']} cubin(s), {redump_plan['kernel_count']} kernel(s)"
    )
    _common._print_timings(args, timer)
    return 0


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import status as _status  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
from kerneltools.sassedit import plan as _plan  # noqa: E402
