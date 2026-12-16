"""Cubin sets: list, export, inspect and install cubins, and the decompile verbs."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from kerneltools.sassedit import session as _session

_S = _session.current


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        dump_dir = Path(args.dir)
        _project._run_session_preflight(args, dump_dir)
        _changes._run_dump_preflight(args, dump_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    _session.emit(f"validated {args.dir}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    try:
        rows = _project._dump_kernel_rows(Path(args.dir))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    if args.json:
        _common.emit_json(rows, indent=2)
        return 0
    _session.emit("cubin\tsm\tkernel\tbin\tstatus\tactive")
    for row in rows:
        sm = row["sm"]
        sm_text = _tools._sm_text(sm)
        active_kernels = row.get("active_kernels")
        if isinstance(active_kernels, list):
            active_text = ",".join(str(item) for item in active_kernels) or "-"
        else:
            active_text = "-"
        _session.emit(
            f"{row['cubin_dir']}\t{sm_text}\t{row['kernel']}\t"
            f"{row['bin']}\t{row['status']}\t{active_text}"
        )
    return 0


def cmd_list_cubins(args: argparse.Namespace) -> int:
    try:
        rows = _project._dump_cubin_rows(Path(args.dir))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    if args.json:
        _common.emit_json(rows, indent=2)
        return 0
    _session.emit("cubin\tidx\tsm\tcompression\tstatus\tmanifest\tactive\tcurrent_size")
    for row in rows:
        sm = row["sm"]
        sm_text = _tools._sm_text(sm)
        manifest_kernels = row.get("manifest_kernels")
        active_kernels = row.get("active_kernels")
        manifest_text = ",".join(str(item) for item in manifest_kernels) if isinstance(manifest_kernels, list) else ""
        active_text = ",".join(str(item) for item in active_kernels) if isinstance(active_kernels, list) else ""
        _session.emit(
            f"{row['cubin_dir']}\t{row['cubin_idx']}\t{sm_text}\t{row['compression']}\t"
            f"{row['status']}\t{manifest_text or '-'}\t{active_text or '-'}\t{row['current_cubin_size']}"
        )
    return 0


def cmd_export_cubins(args: argparse.Namespace) -> int:
    """Export whole cubins from a bundle once the preflight confirms its fingerprints."""
    dump_dir = Path(args.dir)
    out_dir = Path(args.out)
    timer = _common._timer_from_args(args)
    try:
        with timer.phase("session-preflight"):
            _project._run_session_preflight(args, dump_dir)
        with timer.phase("load-manifest"):
            manifest = _project._load_dump_manifest(dump_dir)
        with timer.phase("cubin-rows"):
            rows_by_dir = {str(row["cubin_dir"]): row for row in _project._dump_cubin_rows(dump_dir)}
        with timer.phase("destination-preflight"):
            if out_dir.exists():
                if not args.overwrite:
                    raise ValueError(f"{out_dir}: export destination already exists")
                if not out_dir.is_dir():
                    raise ValueError(f"{out_dir}: export destination exists and is not a directory")
            else:
                out_dir.mkdir(parents=True)
        exported: list[dict[str, object]] = []
        with timer.phase("copy-cubins"):
            for cubin in manifest.get("cubins", []):
                cubin_dir = str(cubin["dir"])
                src = dump_dir / cubin_dir / "cubin.cubin"
                dst = out_dir / f"{cubin_dir}.cubin"
                if dst.exists() and not args.overwrite:
                    raise ValueError(f"{dst}: exported cubin already exists")
                data = src.read_bytes()
                shutil.copy2(src, dst)
                row = rows_by_dir[cubin_dir]
                exported.append(
                    {
                        "cubin_dir": cubin_dir, "cubin_idx": cubin["idx"], "path": dst.name,
                        "sm": row.get("active_sm"), "compression": row.get("compression"),
                        "manifest_kernels": row.get("manifest_kernels", []),
                        "active_kernels": row.get("active_kernels", []),
                        "whole_cubin_replaced": row.get("whole_cubin_replaced", False),
                        "size": len(data), "sha256": _tools._sha256_bytes(data),
                    }
                )
        report = {
            "format": "qrc-cubin-set-v1",
            "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "dump_dir": str(dump_dir), "out_dir": str(out_dir), "cubin_count": len(exported),
            "cubins": exported,
        }
        _common._attach_timings(report, args, timer)
        (out_dir / _common.CUBIN_SET_MANIFEST_NAME).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    if args.json:
        _common.emit_json(report, indent=2, sort_keys=True)
        return 0
    _session.emit(f"exported {len(exported)} cubin(s) from {dump_dir} -> {out_dir}")
    _session.emit("cubin\tidx\tsm\tkernels\tsize\tsha256\tpath")
    for row in exported:
        kernels = row.get("active_kernels")
        kernel_text = ",".join(str(item) for item in kernels) if isinstance(kernels, list) else ""
        sm = row.get("sm")
        sm_text = _tools._sm_text(sm)
        _session.emit(
            f"{row['cubin_dir']}\t{row['cubin_idx']}\t{sm_text}\t{kernel_text or '-'}\t"
            f"{row['size']}\t{str(row['sha256'])[:16]}\t{row['path']}"
        )
    _common._print_timings(args, timer)
    return 0


def _inspect_raw_cubin(path: Path) -> dict:
    if not path.exists():
        raise ValueError(f"{path}: missing replacement cubin")
    if not path.is_file():
        raise ValueError(f"{path}: replacement cubin is not a file")
    key, data = _files._cached_file(path)
    cached = _S().raw_cubin_inspect.get(key)
    if cached is not None:
        return copy.deepcopy(cached)
    with tempfile.TemporaryDirectory(prefix="qrc_inspect_cubin_") as tmp:
        tmpdir = Path(tmp)
        _project._cuda_edit_dump(path, tmpdir, f"{path}: cuda-edit could not parse replacement cubin", expected=data)
        manifest = json.loads((tmpdir / "manifest.json").read_text())
    kind = manifest.get("input", {}).get("kind")
    if kind != "cubin":
        raise ValueError(f"{path}: replacement must be a raw cubin, got input kind {kind!r}")
    cubins = manifest.get("cubins")
    if not isinstance(cubins, list) or len(cubins) != 1 or not isinstance(cubins[0], dict):
        raise ValueError(f"{path}: replacement raw cubin inspection produced malformed manifest")
    _session.memo_put(_S().raw_cubin_inspect, key, copy.deepcopy(cubins[0]))
    return copy.deepcopy(cubins[0])


def _raw_cubin_summary(path: Path, info: dict | None = None) -> dict[str, object]:
    if info is None:
        info = _inspect_raw_cubin(path)
    data = path.read_bytes()
    kernels = _project._kernel_names_from_inspected_cubin(info, path)
    return {
        "path": str(path), "sm": info.get("sm"), "size": len(data),
        "sha256": _tools._sha256_bytes(data), "kernels": kernels, "kernel_count": len(kernels),
    }


def _parse_exact_kernel_list(value: str, option: str) -> list[str]:
    return _project._parse_csv_list(value, option, "kernel names")


def cmd_inspect_cubin(args: argparse.Namespace) -> int:
    cubin_path = Path(args.cubin)
    try:
        row = _raw_cubin_summary(cubin_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    if args.json:
        _common.emit_json(row, indent=2)
        return 0
    sm = row["sm"]
    sm_text = _tools._sm_text(sm)
    kernels = row.get("kernels")
    kernel_text = ",".join(str(item) for item in kernels) if isinstance(kernels, list) else ""
    _session.emit("path\tsm\tkernels\tsize\tsha256")
    _session.emit(f"{row['path']}\t{sm_text}\t{kernel_text or '-'}\t{row['size']}\t{row['sha256']}")
    return 0


def _find_manifest_cubin(dump_dir: Path, cubin_dir: str) -> dict:
    manifest = _project._load_dump_manifest(dump_dir)
    for cubin in manifest.get("cubins", []):
        if cubin.get("dir") == cubin_dir:
            return cubin
    options = ", ".join(cubin["dir"] for cubin in manifest.get("cubins", [])) or "(none)"
    raise ValueError(f"{dump_dir}: no cubin directory {cubin_dir!r}; expected one of: {options}")


def _clean_workspace_sass_rows_for_cubin(dump_dir: Path, cubin_dir: str) -> dict[Path, dict]:
    workspace = _workspace._load_workspace_manifest(dump_dir)
    rows: dict[Path, dict] = {}
    for row in workspace.get("kernels", []):
        if not isinstance(row, dict) or row.get("cubin_dir") != cubin_dir:
            continue
        sass_rel = PurePosixPath(str(row["sass"]))
        rows[dump_dir.joinpath(*sass_rel.parts)] = row
    return rows


def _validate_clean_workspace_sass_files(
    dump_dir: Path, cubin: dict, original_kernels: dict[str, bytes], *, action: str,
) -> None:
    cdir = dump_dir / cubin["dir"]
    sass_files = _project._workspace_source_candidates(cdir)
    if not sass_files:
        return
    try:
        workspace_rows = _clean_workspace_sass_rows_for_cubin(dump_dir, cubin["dir"])
    except ValueError as exc:
        names = ", ".join(path.name for path in sass_files)
        raise ValueError(f"{cdir}: remove kernel-level SASS files before whole-cubin {action}: {names}") from exc
    manifest_kernels = {kernel["name"]: kernel for kernel in cubin.get("kernels", [])}
    for sass_path in sass_files:
        row = workspace_rows.get(sass_path)
        if row is None:
            raise ValueError(
                f"{sass_path}: unknown SASS file would be ignored by whole-cubin {action}; "
                "remove it or install the kernel edit instead"
            )
        kernel_name = str(row["kernel"])
        kernel = manifest_kernels.get(kernel_name)
        expected = original_kernels.get(kernel_name)
        if kernel is None or expected is None:
            raise ValueError(
                f"{sass_path}: workspace SASS references manifest kernel {kernel_name!r}, "
                f"but {cubin['dir']} no longer has matching original bytes"
            )
        words, origins, attrs, source_meta = _jsonl._read_text_program_with_meta(sass_path)
        _workspace._validate_workspace_text_identity(
            sass_path, source_meta, cubin_dir=cubin["dir"], kernel=kernel, row=row,
        )
        _changes._validate_text_provenance(origins, attrs, source_meta)
        current = _tools._instruction_bytes(words)
        if current != expected:
            raise ValueError(
                f"{sass_path}: changed workspace SASS would be ignored by whole-cubin {action}; "
                "apply or discard kernel-level edits before replacing cubin.cubin"
            )


def _validate_clean_workspace_human_views_for_cubin(dump_dir: Path, cubin: dict, *, action: str) -> None:
    cdir = dump_dir / cubin["dir"]
    human_files = sorted(cdir.glob(f"*{_common.WORKSPACE_HUMAN_SASS_EXT}"))
    if not human_files:
        return
    try:
        workspace = _workspace._load_workspace_manifest(dump_dir)
    except ValueError as exc:
        names = ", ".join(path.name for path in human_files)
        raise ValueError(f"{cdir}: remove human SASS files before whole-cubin {action}: {names}") from exc
    workspace_rows: dict[Path, dict[str, object]] = {}
    for row in workspace.get("kernels", []):
        if not isinstance(row, dict) or row.get("cubin_dir") != cubin["dir"]:
            continue
        human_value = row.get("human_sass")
        if isinstance(human_value, str) and human_value:
            human_rel = PurePosixPath(human_value)
            workspace_rows[dump_dir.joinpath(*human_rel.parts)] = row
    conflicts: list[str] = []
    for human_path in human_files:
        row = workspace_rows.get(human_path)
        if row is None:
            raise ValueError(
                f"{human_path}: unknown human SASS view would be ignored by whole-cubin {action}; "
                "remove it or dehumanize it into the matching .sass.jsonl source"
            )
        source_changed = _status._workspace_source_changed(dump_dir, row)
        status = _status._workspace_human_view_status(dump_dir, row, source_changed=source_changed)
        if not status.get("human_view_conflict"):
            continue
        conflicts.append(
            f"{row.get('cubin_dir')}:{row.get('kernel')} "
            f"({status.get('human_sass')}, {status.get('human_view_status')})"
        )
    if conflicts:
        raise ValueError(
            f"{dump_dir / cubin['dir']}: changed human SASS view(s) would be ignored by whole-cubin {action}: "
            f"{', '.join(conflicts)}. Run dehumanize-text to update the .sass.jsonl source, "
            "or discard/regenerate the .hsass file."
        )


def _reject_whole_cubin_kernel_edits(dump_dir: Path, cubin: dict) -> None:
    cdir = dump_dir / cubin["dir"]
    map_files = sorted(cdir.glob("*.map"))
    if map_files:
        names = ", ".join(path.name for path in map_files)
        raise ValueError(f"{cdir}: remove kernel-level edit files before whole-cubin install: {names}")
    current = _project._dump_original_cubin_kernels(cdir / "cubin.cubin")
    _validate_clean_workspace_sass_files(dump_dir, cubin, current, action="install")
    _validate_clean_workspace_human_views_for_cubin(dump_dir, cubin, action="install")
    for kernel in cubin.get("kernels", []):
        bin_path = cdir / kernel["bin"]
        if not bin_path.is_file():
            raise ValueError(f"{bin_path}: missing kernel bin before whole-cubin install")
        expected = current.get(kernel["name"])
        if expected is None:
            raise ValueError(
                f"{cdir / 'cubin.cubin'}: current cubin no longer contains manifest kernel "
                f"{kernel['name']!r}; re-dump before whole-cubin install"
            )
        if bin_path.read_bytes() != expected:
            raise ValueError(
                f"{bin_path}: changed kernel bin would be ignored by whole-cubin install; "
                "apply or discard kernel-level edits before replacing cubin.cubin"
            )


def _whole_cubin_replacement_plan(
    dump_dir: Path, cubin_dir: str, replacement: Path, *, expect_current_sha256: str | None = None,
    expect_replacement_sha256: str | None = None, expect_replacement_kernels: str | None = None,
) -> tuple[dict[str, object], Path, bytes]:
    target = _find_manifest_cubin(dump_dir, cubin_dir)
    src_info = _inspect_raw_cubin(replacement)
    data = replacement.read_bytes()
    if expect_replacement_sha256 is not None:
        expected_replacement_sha = _project._normalize_sha256_guard(
            expect_replacement_sha256,
            "--expect-replacement-sha256",
        )
        got_replacement_sha = _tools._sha256_bytes(data)
        if got_replacement_sha != expected_replacement_sha:
            raise ValueError(
                f"{replacement}: replacement sha256 mismatch: "
                f"expected {expected_replacement_sha}, got {got_replacement_sha}"
            )
    replacement_kernels = _project._kernel_names_from_inspected_cubin(src_info, replacement)
    manifest_kernels = [str(kernel["name"]) for kernel in target.get("kernels", [])]
    if expect_replacement_kernels is not None:
        expected_kernels = _parse_exact_kernel_list(
            expect_replacement_kernels,
            "--expect-replacement-kernels",
        )
        if sorted(replacement_kernels) != sorted(expected_kernels) or len(replacement_kernels) != len(expected_kernels):
            expected_text = ",".join(expected_kernels) or "-"
            got_text = ",".join(replacement_kernels) or "-"
            raise ValueError(
                f"{replacement}: replacement kernels mismatch: expected {expected_text}, got {got_text}"
            )
    target_sm = target.get("sm")
    source_sm = src_info.get("sm")
    if not isinstance(source_sm, int) or not isinstance(target_sm, int):
        raise ValueError(
            f"{replacement}: could not compare replacement SM {source_sm!r} with target SM {target_sm!r}"
        )
    if source_sm != target_sm:
        raise ValueError(
            f"{replacement}: replacement is sm_{source_sm}, but {cubin_dir} is sm_{target_sm}"
        )
    cdir = dump_dir / cubin_dir
    _reject_whole_cubin_kernel_edits(dump_dir, target)
    dst = cdir / "cubin.cubin"
    before = dst.read_bytes()
    if expect_current_sha256 is not None:
        expected_sha = _project._normalize_sha256_guard(expect_current_sha256, "--expect-current-sha256")
        got = _tools._sha256_bytes(before)
        if got != expected_sha:
            raise ValueError(f"{dst}: current sha256 mismatch: expected {expected_sha}, got {got}")
    row = {
        "cubin_dir": cubin_dir, "dst": str(PurePosixPath(cubin_dir) / "cubin.cubin"),
        "replacement": str(replacement), "sm": source_sm, "kernels": replacement_kernels,
        **_project._kernel_set_diff(manifest_kernels, replacement_kernels),
        "before_size": len(before), "replacement_size": len(data),
        "size_delta": len(data) - len(before), "before_sha256": _tools._sha256_bytes(before),
        "replacement_sha256": _tools._sha256_bytes(data), "changed": data != before,
    }
    return row, dst, data


def cmd_install_cubin(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    replacement = Path(args.cubin)
    try:
        _project._validate_manifest_input_current(dump_dir)
        row, dst, data = _whole_cubin_replacement_plan(
            dump_dir, args.cubin_dir, replacement, expect_current_sha256=args.expect_current_sha256,
            expect_replacement_sha256=args.expect_replacement_sha256,
            expect_replacement_kernels=args.expect_replacement_kernels,
        )
        dst.write_bytes(data)
        written_reports = _status._write_project_bundle_reports(dump_dir) if row["changed"] else []
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    refreshed_text = f"; refreshed {','.join(written_reports)}" if written_reports else ""
    _session.emit(
        f"installed whole cubin {replacement} -> {dst.relative_to(dump_dir)} "
        f"(sm_{row['sm']}, {len(data)} bytes, "
        f"kernels {_project._kernel_list_text(row.get('manifest_kernels'))} -> "
        f"{_project._kernel_list_text(row.get('replacement_kernels'))}, "
        f"sha256={_tools._sha256_bytes(data)})"
        f"{refreshed_text}"
    )
    return 0


def _discover_replacement_cubins(root: Path) -> list[tuple[str, Path]]:
    if not root.is_dir():
        raise ValueError(f"{root}: replacement cubin set must be a directory")
    found: dict[str, Path] = {}
    for child in sorted(root.iterdir()):
        cubin_dir: str | None = None
        replacement: Path | None = None
        if child.is_dir() and (child / "cubin.cubin").is_file():
            cubin_dir = child.name
            replacement = child / "cubin.cubin"
        elif child.is_file() and child.suffix == ".cubin":
            cubin_dir = child.stem
            replacement = child
        if cubin_dir is None or replacement is None:
            continue
        cubin_dir = _project._safe_cli_component(cubin_dir, "replacement cubin set")
        previous = found.get(cubin_dir)
        if previous is not None:
            raise ValueError(
                f"{root}: replacement cubin set contains duplicate {cubin_dir}: {previous} and {replacement}"
            )
        found[cubin_dir] = replacement
    if not found:
        raise ValueError(f"{root}: no replacements found; use cubinN.cubin files or cubinN/cubin.cubin directories")
    return sorted(found.items())


def _load_cubin_set_manifest(root: Path) -> tuple[Path, dict[str, dict[str, object]]] | None:
    manifest_path = root / _common.CUBIN_SET_MANIFEST_NAME
    if not manifest_path.exists():
        return None
    if not manifest_path.is_file():
        raise ValueError(f"{manifest_path}: cubin-set manifest is not a file")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path}: cubin-set manifest root must be an object")
    if manifest.get("format") != "qrc-cubin-set-v1":
        raise ValueError(f"{manifest_path}: unsupported cubin-set manifest format {manifest.get('format')!r}")
    cubins = manifest.get("cubins")
    if not isinstance(cubins, list):
        raise ValueError(f"{manifest_path}: cubin-set manifest cubins must be a list")
    cubin_count = manifest.get("cubin_count")
    if cubin_count is not None and cubin_count != len(cubins):
        raise ValueError(
            f"{manifest_path}: cubin_count {cubin_count!r} does not match {len(cubins)} cubin entries"
        )

    rows: dict[str, dict[str, object]] = {}
    for idx, row in enumerate(cubins):
        if not isinstance(row, dict):
            raise ValueError(f"{manifest_path}: cubin-set manifest cubins[{idx}] must be an object")
        cubin_dir = _project._safe_manifest_component(row.get("cubin_dir"), manifest_path, f"cubins[{idx}].cubin_dir")
        if cubin_dir in rows:
            raise ValueError(f"{manifest_path}: duplicate cubin-set entry for {cubin_dir}")
        cubin_idx = row.get("cubin_idx")
        if not isinstance(cubin_idx, int) or cubin_idx < 0:
            raise ValueError(f"{manifest_path}: cubin-set {cubin_dir} cubin_idx must be a non-negative integer")
        size = row.get("size")
        if not isinstance(size, int) or size < 0:
            raise ValueError(f"{manifest_path}: cubin-set {cubin_dir} size must be a non-negative integer")
        sha256 = row.get("sha256")
        if not isinstance(sha256, str):
            raise ValueError(f"{manifest_path}: cubin-set {cubin_dir} sha256 must be a string")
        rows[cubin_dir] = {
            **row, "cubin_dir": cubin_dir, "cubin_idx": cubin_idx, "size": size,
            "sha256": _project._normalize_sha256_guard(sha256, f"{manifest_path}: cubin-set {cubin_dir} sha256"),
        }
    return manifest_path, rows


def _validate_cubin_set_manifest_for_candidates(
    dump_dir: Path, manifest_path: Path, rows_by_dir: dict[str, dict[str, object]],
    candidates: list[tuple[str, Path]],
) -> None:
    manifest = _project._load_dump_manifest(dump_dir)
    cubins_by_dir = {str(cubin["dir"]): cubin for cubin in manifest.get("cubins", [])}
    candidate_dirs = {cubin_dir for cubin_dir, _replacement in candidates}
    manifest_dirs = set(rows_by_dir)
    project_dirs = set(cubins_by_dir)
    missing_project = sorted(project_dirs - manifest_dirs)
    extra_project = sorted(manifest_dirs - project_dirs)
    if missing_project or extra_project:
        details: list[str] = []
        if missing_project:
            details.append(f"missing={','.join(missing_project)}")
        if extra_project:
            details.append(f"extra={','.join(extra_project)}")
        raise ValueError(
            f"{manifest_path}: exported cubin set does not match target project cubin slots "
            f"({'; '.join(details)}). Re-export cubins from this project, or remove "
            f"{_common.CUBIN_SET_MANIFEST_NAME} to use a manual partial replacement directory"
        )
    missing = sorted(manifest_dirs - candidate_dirs)
    extra = sorted(candidate_dirs - manifest_dirs)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing={','.join(missing)}")
        if extra:
            details.append(f"extra={','.join(extra)}")
        raise ValueError(
            f"{manifest_path}: replacement candidates do not match exported cubin set "
            f"({'; '.join(details)}). Restore the complete export set, or remove "
            f"{_common.CUBIN_SET_MANIFEST_NAME} to use a manual partial replacement directory"
        )
    for cubin_dir, _replacement in candidates:
        row = rows_by_dir.get(cubin_dir)
        if row is None:
            raise ValueError(
                f"{manifest_path}: replacement candidate {cubin_dir} is not listed in the exported cubin set; "
                f"remove {_common.CUBIN_SET_MANIFEST_NAME} to use a manual replacement directory"
            )
        target = cubins_by_dir.get(cubin_dir)
        if target is None:
            raise ValueError(f"{manifest_path}: replacement candidate {cubin_dir} is not present in {dump_dir}")
        if row["cubin_idx"] != target.get("idx"):
            raise ValueError(
                f"{manifest_path}: cubin-set {cubin_dir} idx mismatch: "
                f"exported {row['cubin_idx']}, target {target.get('idx')}"
            )
        row_sm = row.get("sm")
        target_sm = target.get("sm")
        if row_sm is not None and not isinstance(row_sm, int):
            raise ValueError(f"{manifest_path}: cubin-set {cubin_dir} sm must be an integer or null")
        if row_sm is not None and row_sm != target_sm:
            raise ValueError(
                f"{manifest_path}: cubin-set {cubin_dir} SM mismatch: "
                f"exported sm_{row_sm}, target sm_{target_sm}"
            )
        current = (dump_dir / cubin_dir / "cubin.cubin").read_bytes()
        current_sha = _tools._sha256_bytes(current)
        if len(current) != row["size"] or current_sha != row["sha256"]:
            raise ValueError(
                f"{manifest_path}: {cubin_dir} current cubin does not match exported cubin set: "
                f"expected {row['size']} bytes sha256 {row['sha256']}, "
                f"got {len(current)} bytes sha256 {current_sha}. "
                "Re-export cubins from this project or remove qrc_cubin_set.json to use a manual replacement directory"
            )


def cmd_install_cubins(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    replacement_dir = Path(args.replacements)
    timer = _common._timer_from_args(args)
    try:
        with timer.phase("manifest-input-preflight"):
            _project._validate_manifest_input_current(dump_dir)
        with timer.phase("discover-replacements"):
            candidates = _discover_replacement_cubins(replacement_dir)
        with timer.phase("candidate-count-check"):
            if args.expect_count is not None and len(candidates) != args.expect_count:
                raise ValueError(
                    f"{replacement_dir}: expected {args.expect_count} replacement cubin(s), got {len(candidates)}"
                )
        with timer.phase("load-cubin-set-manifest"):
            cubin_set_manifest = _load_cubin_set_manifest(replacement_dir)
        if cubin_set_manifest is not None:
            with timer.phase("validate-cubin-set-manifest"):
                _validate_cubin_set_manifest_for_candidates(
                    dump_dir, cubin_set_manifest[0], cubin_set_manifest[1], candidates,
                )
        rows: list[dict[str, object]] = []
        pending: list[tuple[Path, bytes]] = []
        with timer.phase("plan-replacements"):
            for cubin_dir, replacement in candidates:
                row, dst, data = _whole_cubin_replacement_plan(dump_dir, cubin_dir, replacement)
                rows.append(row)
                if row["changed"]:
                    pending.append((dst, data))
        with timer.phase("empty-change-check"):
            if args.fail_if_empty and not pending:
                raise ValueError(f"{replacement_dir}: no changed replacement cubins")
        with timer.phase("write-replacements"):
            if not args.dry_run:
                for dst, data in pending:
                    dst.write_bytes(data)
        with timer.phase("project-report-refresh"):
            written_reports = _status._write_project_bundle_reports(dump_dir) if pending and not args.dry_run else []
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    report = {
        "format": "qrc-install-cubins-v1", "dump_dir": str(dump_dir),
        "replacements": str(replacement_dir), "dry_run": bool(args.dry_run),
        "candidate_count": len(rows), "changed_count": len(pending),
        "changed_cubins": [str(row["cubin_dir"]) for row in rows if row["changed"]],
        "cubin_set_manifest": str(cubin_set_manifest[0]) if cubin_set_manifest is not None else None,
        "cubin_set_manifest_validated": cubin_set_manifest is not None,
        "refreshed_reports": written_reports, "rows": rows,
    }
    _common._attach_timings(report, args, timer)
    if args.json:
        _common.emit_json(report, indent=2, sort_keys=True)
        return 0
    action = "would install" if args.dry_run else "installed"
    _session.emit(
        f"{action} {report['changed_count']} changed cubin(s) "
        f"from {replacement_dir} into {dump_dir} ({report['candidate_count']} candidate(s))"
    )
    if cubin_set_manifest is not None:
        _session.emit(f"validated cubin-set manifest: {_common.CUBIN_SET_MANIFEST_NAME}")
    if written_reports:
        _session.emit(f"refreshed project reports: {','.join(written_reports)}")
    if rows:
        _session.emit("cubin\tchanged\tsm\tkernel_set\tmanifest\treplacement_kernels\tsize_delta\treplacement_sha256\treplacement")
        for row in rows:
            _session.emit(
                f"{row['cubin_dir']}\t{'yes' if row['changed'] else 'no'}\t"
                f"sm_{row['sm']}\t{row['kernel_set_status']}\t"
                f"{_project._kernel_list_text(row.get('manifest_kernels'))}\t"
                f"{_project._kernel_list_text(row.get('replacement_kernels'))}\t"
                f"{row['size_delta']}\t"
                f"{str(row['replacement_sha256'])[:16]}\t{row['replacement']}"
            )
    _common._print_timings(args, timer)
    return 0


def cmd_import_cubins(args: argparse.Namespace) -> int:
    """Install edited whole cubins back into a bundle (alias of install-cubins)."""
    return cmd_install_cubins(args)


def cmd_decompile_all(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    try:
        _project._run_session_preflight(args, dump_dir)
        workspace = _workspace._decompile_all_dump(
            dump_dir, labels=not args.no_labels, no_indirect_targets=args.no_indirect_targets,
            overwrite=args.overwrite, allow_undecoded=args.allow_undecoded,
        )
        written_reports = _status._write_project_bundle_reports(dump_dir, _status._project_report_refresh_args(args))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    workspace = {
        **workspace, "refreshed_reports": written_reports,
        "refreshed_guide": _common.PROJECT_GUIDE_NAME,
    }
    if args.json:
        _common.emit_json(workspace, indent=2, sort_keys=True)
        return 0
    _session.emit(f"wrote {workspace['kernel_count']} SASS file(s) and {_common.WORKSPACE_MANIFEST_NAME}")
    _session.emit(f"refreshed project reports: {','.join(written_reports)}")
    _session.emit(f"refreshed project guide: {_common.PROJECT_GUIDE_NAME}")
    rows = workspace.get("kernels")
    if isinstance(rows, list) and rows:
        _session.emit("cubin\tsm\tkernel\tbin\tsass\tinstructions")
        for row in rows:
            sm = row.get("sm")
            sm_text = _tools._sm_text(sm)
            _session.emit(
                f"{row['cubin_dir']}\t{sm_text}\t{row['kernel']}\t"
                f"{row['bin']}\t{row['sass']}\t{row['instruction_count']}"
            )
    return 0


def cmd_decompile_bin(args: argparse.Namespace) -> int:
    try:
        input_path = Path(args.input)
        words = _tools._read_instruction_words(input_path)
        source_meta = _jsonl._source_meta_for_bin(input_path, words, getattr(args, "kernel", None))
        indirect_targets: dict[int, list[int]] = {}
        if args.indirect_targets_cubin:
            if not args.labels:
                raise ValueError("--indirect-targets-cubin requires --labels")
            _tools._set_active_sm(_tools._sm_from_cubin(Path(args.indirect_targets_cubin)))
            kernel = args.kernel or source_meta["source_kernel"]
            indirect_targets = _project._indirect_targets_for_decompile(
                Path(args.indirect_targets_cubin), kernel, len(words) * 16,
            )
        extra_targets = [target for targets in indirect_targets.values() for target in targets]
        Path(args.out).write_text(
            _jsonl._build_program_text(
                words, labels=args.labels, source_meta=source_meta,
                extra_label_targets=extra_targets, indirect_targets_by_branch=indirect_targets,
                allow_undecoded=args.allow_undecoded,
            )
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    _session.emit(f"wrote {len(words)} instruction(s) to {args.out}")
    return 0


def _find_dump_kernel(
    dump_dir: Path, kernel_name: str, cubin_dir: str | None = None,
) -> tuple[Path, Path, dict, dict]:
    try:
        manifest = _project._load_dump_manifest(dump_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    matches: list[tuple[Path, Path, dict, dict]] = []
    for cubin in manifest.get("cubins", []):
        if cubin_dir is not None and cubin.get("dir") != cubin_dir:
            continue
        cdir = dump_dir / cubin["dir"]
        for kernel in cubin.get("kernels", []):
            if kernel.get("name") == kernel_name:
                matches.append((cdir / kernel["bin"], cdir / "cubin.cubin", kernel, cubin))
    if not matches:
        scope = f" in {cubin_dir}" if cubin_dir else ""
        raise SystemExit(f"{dump_dir}: no kernel {kernel_name!r}{scope}")
    if len(matches) != 1:
        options = ", ".join(
            str(bin_path.relative_to(dump_dir)) for bin_path, _cubin_path, _kernel, _cubin in matches
        )
        raise SystemExit(f"{dump_dir}: kernel {kernel_name!r} is ambiguous; use --cubin-dir ({options})")
    return matches[0]


def cmd_decompile_dump(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    bin_path, cubin_path, kernel, cubin = _find_dump_kernel(dump_dir, args.kernel, args.cubin_dir)
    try:
        _project._validate_manifest_input_current(dump_dir)
        _project._reject_kernel_level_access_to_replaced_cubin(dump_dir, cubin, action="decompile-dump")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    text, instruction_count, _indirect_targets = _workspace._decompile_kernel_text_from_dump(
        bin_path, cubin_path, kernel, labels=args.labels,
        no_indirect_targets=args.no_indirect_targets, allow_undecoded=args.allow_undecoded,
    )
    Path(args.out).write_text(text)
    _session.emit(f"wrote {instruction_count} instruction(s) from {bin_path.relative_to(dump_dir)} to {args.out}")
    return 0


def cmd_install_bin(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    src_bin = Path(args.bin)
    if not src_bin.exists():
        raise SystemExit(f"{src_bin}: missing kernel bin")
    data = src_bin.read_bytes()
    if len(data) % 16:
        raise SystemExit(f"{src_bin}: size {len(data)} is not a multiple of 16")
    dst_bin, cubin_path, kernel, cubin = _find_dump_kernel(dump_dir, args.kernel, args.cubin_dir)
    if args.expect_bin_sha256 is not None:
        try:
            expected_bin_sha = _project._normalize_sha256_guard(args.expect_bin_sha256, "--expect-bin-sha256")
        except ValueError as exc:
            return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
        got_bin_sha = _tools._sha256_bytes(data)
        if got_bin_sha != expected_bin_sha:
            return _session.refuse(f"error: {src_bin}: replacement bin sha256 mismatch: "
                f"expected {expected_bin_sha}, got {got_bin_sha}", rc=1, file=sys.stderr)
    try:
        _project._validate_manifest_input_current(dump_dir)
        _project._reject_kernel_level_access_to_replaced_cubin(dump_dir, cubin, action="install-bin")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    map_dst = dst_bin.with_suffix(".map")
    src_map = Path(args.map) if args.map else None
    orig_len = int(kernel["orig_len"])
    if src_map is None:
        if len(data) != orig_len:
            raise SystemExit(
                f"{src_bin}: edited body is 0x{len(data):x} bytes but original {args.kernel} "
                f"is 0x{orig_len:x}; growing/shrinking installs require --map"
            )
        if map_dst.exists():
            raise SystemExit(
                f"{map_dst}: existing map would affect apply; pass --map explicitly "
                "or remove the stale map before a bin-only install"
            )
    elif not src_map.exists():
        raise SystemExit(f"{src_map}: missing provenance map")
    else:
        try:
            mapping = _project._validate_map_for_kernel_install(
                src_map, len(data), dst_bin.parent.name, dst_bin.name, kernel, cubin_path,
            )
            records = _project._parse_indirect_branch_targets(cubin_path).get(kernel["name"], [])
            _changes._validate_indirect_branch_mapping_safety(src_map, mapping, records)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    if args.expect_current_sha256 is not None:
        try:
            expected_current_sha = _project._normalize_sha256_guard(args.expect_current_sha256, "--expect-current-sha256")
        except ValueError as exc:
            return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
        got_current_sha = _tools._sha256_bytes(dst_bin.read_bytes())
        if got_current_sha != expected_current_sha:
            return _session.refuse(f"error: {dst_bin}: current sha256 mismatch: "
                f"expected {expected_current_sha}, got {got_current_sha}", rc=1, file=sys.stderr)
    before_bin = dst_bin.read_bytes()
    before_map = map_dst.read_bytes() if map_dst.exists() else None
    src_map_data = src_map.read_bytes() if src_map is not None else None
    changed = data != before_bin or (src_map_data is not None and src_map_data != before_map)
    dst_bin.write_bytes(data)
    message = f"installed {src_bin} -> {dst_bin.relative_to(dump_dir)}"
    if src_map is not None and src_map_data is not None:
        map_dst.write_bytes(src_map_data)
        message += f" and {src_map} -> {map_dst.relative_to(dump_dir)}"
    if changed:
        try:
            written_reports = _status._write_project_bundle_reports(dump_dir)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
        message += f"; refreshed {','.join(written_reports)}"
    _session.emit(message)
    return 0


def cmd_assemble_text(args: argparse.Namespace) -> int:
    if any(v is not None for v in (args.regcount, args.shared, args.frame)) and not args.map:
        raise SystemExit("--regcount/--shared/--frame only take effect through --map; pass --map as well")
    try:
        words, origins, attrs, source_meta = _jsonl._read_text_program_with_meta(Path(args.input))
        # this chain skips the plan's encode step, so it judges the control words itself
        _cubin.refuse_unencodable_yield(enumerate(words), label=str(args.input))
        if args.map:
            _changes._validate_text_provenance(origins, attrs, source_meta)
        # rows awaiting the scheduler must not leak out as placeholder words: this chain skips
        # apply-project's pass
        pending_sched = [
            idx
            for idx, attr_text in enumerate(attrs)
            if _attrs._attrs_have_sched_pending(attr_text)
        ]
        if pending_sched:
            raise ValueError(
                f"{args.input}: {len(pending_sched)} inserted/changed instruction(s) at {pending_sched} "
                f"still await scheduler-of-record control words (attrs={_common.QRC_SCHED_PENDING_ATTR}); "
                "assemble-text would emit the assembler's placeholder stall-1 words. Apply through "
                "apply-project/assemble-all (which schedule via sass_sched), or re-insert with "
                "explicit --stall/--wait/--wrbar/--rdbar flags"
            )
        # a delete's junction stall is settled by apply-project only, with its NOP pads
        from kerneltools.sassedit.junction import marked_rows
        unsettled = marked_rows(attrs)
        if unsettled:
            raise ValueError(
                f"{args.input}: row(s) {unsettled} hold a deleted run's stall that apply-project settles "
                "(attrs=JUNCTION=...); assemble-text would ship it unsettled and unpadded. Apply through "
                "apply-project/assemble-all"
            )
        map_text = None
        if args.map:
            resources = {
                key: value
                for key, value in {
                    "regcount": args.regcount, "shared": args.shared, "frame": args.frame,
                }.items()
                if value is not None
            }
            if _jtcopy.has_markers(attrs):
                # jump-table copies are judged against the dump's cubin before the map names them;
                # text from no dump cannot be judged
                cubin_path = Path(args.input).parent / "cubin.cubin"
                if not cubin_path.is_file():
                    raise ValueError(
                        f"{args.input}: its rows declare jump-table copies or runs, which are "
                        f"judged against the dump's cubin, and there is no {cubin_path}; "
                        "assemble a workspace source in its dump (or through apply-project)")
                _jtcopy.check_program(origins, attrs, words, cubin_path.read_bytes(),
                                      source_meta.get("source_kernel") or "",
                                      label=str(args.input))
            map_text = _text._format_map(origins, attrs, resources, source_meta)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    _tools._write_instruction_words(Path(args.out), words)
    if map_text is not None:
        Path(args.map).write_text(map_text)
    _session.emit(f"assembled {len(words)} instruction(s) to {args.out}")
    if args.map:
        _session.emit(f"wrote provenance map to {args.map}")
    return 0


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import status as _status  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
from kerneltools.sassedit import jtcopy as _jtcopy  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
