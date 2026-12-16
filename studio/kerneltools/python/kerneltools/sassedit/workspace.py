"""The decompiled workspace: manifest, project guide and the workspace IR."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


_OFFSET_RE = re.compile(r"0x[0-9a-fA-F]+|\b\d+\b")
_NV_INFO_RE = re.compile(r"^\.nv\.info(?:\.(\S+))?$")
_EIATTR_RE = re.compile(r"Attribute:\s*EIATTR_([A-Z0-9_]+)")
_ELF_ROW_RE = re.compile(r"^<0x[0-9a-fA-F]+>$")


def _offsets_from_text(value: str) -> list[int]:
    items = _OFFSET_RE.findall(value)
    return [int(item, 0) for item in items]


def _cuobjdump_plain_offset_lists_by_kernel(cubin_path: Path) -> dict[str, dict[str, list[int]]]:
    """``{kernel: {EIATTR: [offsets]}}`` of the plain offset lists in ``cuobjdump -elf``, memoized like
    _parse_indirect_branch_targets."""
    key, out = _project._cuobjdump_elf_keyed(cubin_path)
    memo = _session.current().plain_offset_lists
    lists = memo.get(key)
    if lists is None:
        lists = _session.memo_put(memo, key, _parse_plain_offset_lists(out))
    return {k: {a: list(v) for a, v in d.items()} for k, d in lists.items()}


def _parse_plain_offset_lists(out: str) -> dict[str, dict[str, list[int]]]:
    lists: dict[str, dict[str, list[int]]] = {}
    current_kernel: str | None = None
    lines = out.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        m_info = _NV_INFO_RE.match(stripped)
        if m_info:
            current_kernel = m_info.group(1)
            i += 1
            continue
        if stripped.startswith(".") and not stripped.startswith(".nv.info"):
            current_kernel = None
            i += 1
            continue
        m_attr = _EIATTR_RE.search(line)
        if m_attr is None or m_attr.group(1) not in _common.PLAIN_OFFSET_LIST_ATTRS:
            i += 1
            continue
        attr = m_attr.group(1)
        value_parts: list[str] = []
        j = i + 1
        saw_value = False
        while j < len(lines):
            value_line = lines[j]
            value_stripped = value_line.strip()
            if value_stripped.startswith(".") or _ELF_ROW_RE.match(value_stripped):
                break
            if "Value:" in value_line:
                saw_value = True
                value_parts.append(value_line.split("Value:", 1)[1])
            elif saw_value:
                value_parts.append(value_line)
            j += 1
        offsets = _offsets_from_text(" ".join(value_parts))
        lists.setdefault(current_kernel or "", {})[attr] = offsets
        i = j
    return lists


def _decompile_kernel_text_from_dump(
    bin_path: Path, cubin_path: Path, kernel: dict, *, labels: bool, no_indirect_targets: bool,
    allow_undecoded: bool,
) -> tuple[str, int, dict[int, list[int]]]:
    words = _tools._read_instruction_words(bin_path)
    source_meta = _jsonl._source_meta_for_bin(bin_path, words, kernel["name"])
    indirect_targets: dict[int, list[int]] = {}
    if labels and not no_indirect_targets:
        indirect_targets = _project._indirect_targets_for_decompile(
            cubin_path, kernel["name"], len(words) * 16, require=False,
        )
    extra_targets = [target for targets in indirect_targets.values() for target in targets]
    text = _jsonl._build_program_text(
        words, labels=labels, source_meta=source_meta, extra_label_targets=extra_targets,
        indirect_targets_by_branch=indirect_targets, allow_undecoded=allow_undecoded,
    )
    return text, len(words), indirect_targets


def _ensure_dump_has_no_edits(dump_dir: Path) -> None:
    report = _changes._dump_change_report(dump_dir)
    if report["rows"]:
        changed_cubins = ",".join(str(item) for item in report["changed_cubins"]) or "-"
        changed_kernels = ",".join(str(item) for item in report["changed_kernels"]) or "-"
        raise ValueError(
            f"{dump_dir}: refusing to bulk-decompile an edited dump; "
            f"changed cubins={changed_cubins}, changed kernels={changed_kernels}. "
            "Apply and re-dump first, or decompile an explicit .bin with decompile-bin."
        )


def _decompile_all_dump(
    dump_dir: Path, *, labels: bool, no_indirect_targets: bool, overwrite: bool,
    allow_undecoded: bool, recorded_dump_dir: Path | None = None,
) -> dict[str, object]:
    manifest = _project._load_dump_manifest(dump_dir)
    _project._validate_manifest_input_current(dump_dir)
    _ensure_dump_has_no_edits(dump_dir)
    shown_dump_dir = recorded_dump_dir or dump_dir
    rows: list[dict[str, object]] = []
    for cubin in manifest.get("cubins", []):
        _project._reject_kernel_level_access_to_replaced_cubin(dump_dir, cubin, action="decompile-all")
        cdir = dump_dir / cubin["dir"]
        cubin_path = cdir / "cubin.cubin"
        for kernel in cubin.get("kernels", []):
            bin_path = cdir / kernel["bin"]
            stem = kernel["bin"].removesuffix(".bin")
            sass_path = cdir / _project._workspace_sass_name(stem)
            legacy_sass_path = cdir / f"{stem}.sass"
            hsass_path = cdir / _project._workspace_human_sass_name(stem)
            if sass_path.exists() and not overwrite:
                raise ValueError(f"{sass_path}: already exists; pass --overwrite to replace it")
            if legacy_sass_path.exists() and not overwrite:
                raise ValueError(f"{legacy_sass_path}: already exists; pass --overwrite to replace it")
            if hsass_path.exists() and not overwrite:
                raise ValueError(f"{hsass_path}: already exists; pass --overwrite to replace it")
            text, instruction_count, indirect_targets = _decompile_kernel_text_from_dump(
                bin_path, cubin_path, kernel, labels=labels,
                no_indirect_targets=no_indirect_targets, allow_undecoded=allow_undecoded,
            )
            sass_path.write_text(text)
            hsass_path.write_text(_text._human_text_from_qrc_text(sass_path))
            if legacy_sass_path != sass_path and legacy_sass_path.exists():
                legacy_sass_path.unlink()
            bin_sha256 = _tools._sha256_file(bin_path)
            sass_sha256 = _tools._sha256_file(sass_path)
            human_sass_sha256 = _tools._sha256_file(hsass_path)
            indirect_target_count = sum(len(targets) for targets in indirect_targets.values())
            rows.append(
                {
                    "cubin_idx": cubin["idx"], "cubin_dir": cubin["dir"], "sm": cubin.get("sm"),
                    "kernel": kernel["name"], "bin": f"{cubin['dir']}/{kernel['bin']}",
                    "sass": sass_path.relative_to(dump_dir).as_posix(),
                    "sass_format": _common.QRC_SASS_JSONL_FORMAT, "sass_sha256": sass_sha256,
                    "human_sass": hsass_path.relative_to(dump_dir).as_posix(),
                    "human_sass_sha256": human_sass_sha256, "instruction_count": instruction_count,
                    "bin_sha256": bin_sha256, "source_bin_sha256": bin_sha256, "labels": labels,
                    "indirect_branch_count": len(indirect_targets),
                    "indirect_target_count": indirect_target_count,
                }
            )
    workspace = {
        "format": "qrc-workspace-v1",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dump_dir": str(shown_dump_dir), "labels": labels,
        "indirect_targets": labels and not no_indirect_targets, "allow_undecoded": allow_undecoded,
        "kernel_count": len(rows), "kernels": rows,
    }
    (dump_dir / _common.WORKSPACE_MANIFEST_NAME).write_text(json.dumps(workspace, indent=2, sort_keys=True) + "\n")
    return workspace


def _safe_workspace_relpath(value: object, workspace_path: Path, field: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{workspace_path}: workspace {field} must be a non-empty string")
    posix = PurePosixPath(value)
    if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
        raise ValueError(f"{workspace_path}: workspace {field} must be a safe relative path, got {value!r}")
    if "\\" in value:
        raise ValueError(f"{workspace_path}: workspace {field} must be a POSIX relative path, got {value!r}")
    return posix


def _load_workspace_manifest(dump_dir: Path) -> dict[str, object]:
    workspace_path = dump_dir / _common.WORKSPACE_MANIFEST_NAME
    if not workspace_path.exists():
        raise ValueError(f"{dump_dir}: missing {_common.WORKSPACE_MANIFEST_NAME}; run decompile-all or dump --decompile-sass")
    ck, data = _files._cached_file(workspace_path)
    # pure on the bytes; each call parses its own dict
    if _files._derived_get(("workspace_ok", ck[2])) is not None:
        return json.loads(data)
    workspace = json.loads(data)
    if not isinstance(workspace, dict):
        raise ValueError(f"{workspace_path}: workspace root must be an object")
    if workspace.get("format") != "qrc-workspace-v1":
        raise ValueError(f"{workspace_path}: unsupported workspace format {workspace.get('format')!r}")
    rows = workspace.get("kernels")
    if not isinstance(rows, list):
        raise ValueError(f"{workspace_path}: workspace kernels must be a list")
    if workspace.get("kernel_count") != len(rows):
        raise ValueError(
            f"{workspace_path}: workspace kernel_count {workspace.get('kernel_count')!r} "
            f"does not match {len(rows)} row(s)"
        )
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{workspace_path}: workspace kernels[{idx}] must be an object")
        cubin_dir = _project._safe_manifest_component(row.get("cubin_dir"), workspace_path, f"kernels[{idx}].cubin_dir")
        kernel = _project._safe_manifest_kernel_name(row.get("kernel"), workspace_path)
        bin_rel = _safe_workspace_relpath(row.get("bin"), workspace_path, f"kernels[{idx}].bin")
        sass_rel = _safe_workspace_relpath(row.get("sass"), workspace_path, f"kernels[{idx}].sass")
        if len(bin_rel.parts) != 2 or bin_rel.parts[0] != cubin_dir or not bin_rel.name.endswith(".bin"):
            raise ValueError(f"{workspace_path}: workspace row for {kernel!r} has bad bin path {str(bin_rel)!r}")
        if (
            len(sass_rel.parts) != 2
            or sass_rel.parts[0] != cubin_dir
            or not sass_rel.name.endswith(_common.WORKSPACE_SASS_JSONL_EXT)
        ):
            raise ValueError(f"{workspace_path}: workspace row for {kernel!r} has bad sass path {str(sass_rel)!r}")
        if not isinstance(row.get("instruction_count"), int) or int(row["instruction_count"]) < 0:
            raise ValueError(f"{workspace_path}: workspace row for {kernel!r} has bad instruction_count")
        _project._normalize_sha256_guard(str(row.get("bin_sha256", "")), f"{workspace_path}: kernels[{idx}].bin_sha256")
        if "sass_sha256" in row:
            _project._normalize_sha256_guard(str(row["sass_sha256"]), f"{workspace_path}: kernels[{idx}].sass_sha256")
        if "human_sass" in row:
            human_rel = _safe_workspace_relpath(row.get("human_sass"), workspace_path, f"kernels[{idx}].human_sass")
            if (
                len(human_rel.parts) != 2
                or human_rel.parts[0] != cubin_dir
                or not human_rel.name.endswith(_common.WORKSPACE_HUMAN_SASS_EXT)
            ):
                raise ValueError(
                    f"{workspace_path}: workspace row for {kernel!r} has bad human_sass path {str(human_rel)!r}"
                )
        if "human_sass_sha256" in row:
            _project._normalize_sha256_guard(
                str(row["human_sass_sha256"]),
                f"{workspace_path}: kernels[{idx}].human_sass_sha256",
            )
    _files._derived_put(("workspace_ok", ck[2]), True)
    return workspace


def _md_code(value: object) -> str:
    return "`" + str(value).replace("`", "\\`") + "`"


def _project_guide_kernel_lines(dump_dir: Path, *, max_rows: int = 20) -> tuple[list[str], int]:
    workspace_path = dump_dir / _common.WORKSPACE_MANIFEST_NAME
    if not workspace_path.exists():
        return [
            "No workspace SASS sources are present. Run `decompile-all` if you",
            "created this bundle with `dump --no-decompile` and now want",
            "per-kernel JSONL sources.",
        ], 0

    workspace = _load_workspace_manifest(dump_dir)
    rows = workspace.get("kernels", [])
    assert isinstance(rows, list)
    lines: list[str] = []
    for row in rows[:max_rows]:
        assert isinstance(row, dict)
        source = row.get("sass")
        human = row.get("human_sass")
        lines.append(
            f"- {_md_code(str(row['cubin_dir']) + ':' + str(row['kernel']))}: "
            f"JSONL {_md_code(source)}"
            + (f", human view {_md_code(human)}" if human else "")
        )
    omitted = len(rows) - len(lines)
    if omitted > 0:
        lines.append(f"- ... {omitted} more row(s); see {_md_code(_common.WORKSPACE_MANIFEST_NAME)}.")
    return lines, len(rows)


def _write_project_guide(dump_dir: Path, *, recorded_dump_dir: Path | None = None) -> None:
    manifest = _project._load_dump_manifest(dump_dir)
    shown_dump_dir = recorded_dump_dir or dump_dir
    # the entry the process's verbs came with: KernelBox's, which runs them all, when it lent one
    script = _sass_verbs.workflow_script(_common.WORKFLOW_SCRIPT)
    cubins = manifest.get("cubins", [])
    assert isinstance(cubins, list)
    manifest_kernel_count = sum(len(cubin.get("kernels", [])) for cubin in cubins if isinstance(cubin, dict))
    workspace_lines, workspace_kernel_count = _project_guide_kernel_lines(dump_dir)
    input_info = manifest.get("input", {})
    if not isinstance(input_info, dict):
        input_info = {}
    input_kind = input_info.get("kind", "unknown")
    input_path = input_info.get("path", manifest.get("input"))
    example_kernel = "cubin0:kernel"
    if (dump_dir / _common.WORKSPACE_MANIFEST_NAME).exists() and workspace_kernel_count:
        workspace = _load_workspace_manifest(dump_dir)
        rows = workspace.get("kernels", [])
        assert isinstance(rows, list)
        first = rows[0]
        assert isinstance(first, dict)
        example_kernel = f"{first['cubin_dir']}:{first['kernel']}"

    lines = [
        "# QuickRunCUDA SASS Project",
        "",
        "This bundle is the QuickRunCUDA workflow state for a real cubin, fatbin,",
        "or host binary. QuickRunCUDA owns extraction, project status, stale-file",
        "guards, cubin import/export, apply, redump, and byte verification.",
        "`sass_isa` owns instruction decode/encode, labels, branch targets,",
        "and future native human SASS syntax.",
        "",
        "This file is generated orientation only; it is not an apply source.",
        "",
        "## Bundle",
        "",
        f"- Directory: {_md_code(shown_dump_dir)}",
        f"- Input: {_md_code(input_path)} ({input_kind})",
        f"- Cubins: {len(cubins)}",
        f"- Manifest kernels: {manifest_kernel_count}",
        f"- Workspace SASS sources: {workspace_kernel_count}",
        "",
        "## Start Here",
        "",
        "Run these commands from the QuickRunCUDA repo, or use the absolute tool",
        "path shown below:",
        "",
        "```sh",
        f"{script} status {shown_dump_dir} --require-session-match",
        f"{script} status {shown_dump_dir} --verify --require-session-match",
        f"{script} edit {shown_dump_dir} /path/to/recipe.json --verify --fail-if-empty",
        f"{script} apply-project {shown_dump_dir} /path/to/patched-artifact /path/to/redump "
        "--require-session-match --fail-if-empty",
        "```",
        "",
        f"When you know the expected changed surface, add guards such as "
        f"`--expect-changed-kernels {example_kernel}` or "
        "`--expect-changed-cubins cubin0`.",
        "",
        "## Editable Files",
        "",
        "The authoritative instruction source is `.sass.jsonl`. The `.hsass` file",
        "is a derived temporary human view; changing only `.hsass` is reported as",
        "a conflict because apply would ignore it.",
        "",
        *workspace_lines,
        "",
        "For arbitrary whole-cubin edits, use:",
        "",
        "```sh",
        f"{script} export-cubins {shown_dump_dir} /path/to/cubin-set --json",
        f"{script} import-cubins {shown_dump_dir} /path/to/cubin-set --dry-run --json",
        f"{script} import-cubins {shown_dump_dir} /path/to/cubin-set --fail-if-empty",
        "```",
        "",
        "See `qrc_project_status.json` and `qrc_project_plan.json` for generated",
        "status/plan snapshots. Refresh them after direct manual edits with:",
        "",
        "```sh",
        f"{script} status {shown_dump_dir} --require-session-match --write-files",
        "```",
        "",
        "See `docs/assembler.md` in the checkout.",
        "",
    ]
    (dump_dir / _common.PROJECT_GUIDE_NAME).write_text("\n".join(lines))


def _workspace_rows_by_kernel(workspace: dict[str, object]) -> dict[tuple[str, str], dict[str, object]]:
    rows = workspace["kernels"]
    assert isinstance(rows, list)
    out: dict[tuple[str, str], dict[str, object]] = {}
    for row in rows:
        assert isinstance(row, dict)
        key = (str(row["cubin_dir"]), str(row["kernel"]))
        if key in out:
            raise ValueError(f"duplicate workspace row for {key[0]}:{key[1]}")
        out[key] = row
    return out


def _manifest_kernel_rows_by_key(manifest: dict) -> dict[tuple[str, str], tuple[dict, dict]]:
    out: dict[tuple[str, str], tuple[dict, dict]] = {}
    for cubin in manifest.get("cubins", []):
        for kernel in cubin.get("kernels", []):
            key = (cubin["dir"], kernel["name"])
            if key in out:
                raise ValueError(f"duplicate manifest kernel row for {key[0]}:{key[1]}")
            out[key] = (cubin, kernel)
    return out


def _matched_workspace_keys(
    dump_dir: Path, manifest: dict, workspace: dict[str, object],
) -> tuple[dict[tuple[str, str], tuple[dict, dict]], dict[tuple[str, str], dict[str, object]]]:
    manifest_by_key = _manifest_kernel_rows_by_key(manifest)
    workspace_by_key = _workspace_rows_by_kernel(workspace)
    if set(workspace_by_key) != set(manifest_by_key):
        expected = ",".join(f"{c}:{k}" for c, k in sorted(manifest_by_key)) or "-"
        got = ",".join(f"{c}:{k}" for c, k in sorted(workspace_by_key)) or "-"
        raise ValueError(f"{dump_dir}: workspace kernel set mismatch: expected {expected}, got {got}")
    return manifest_by_key, workspace_by_key


def _workspace_human_views_by_sass(dump_dir: Path) -> dict[Path, Path]:
    workspace_path = dump_dir / _common.WORKSPACE_MANIFEST_NAME
    workspace = _load_workspace_manifest(dump_dir)
    out: dict[Path, Path] = {}
    for idx, row in enumerate(workspace.get("kernels", [])):
        if not isinstance(row, dict):
            continue
        human_value = row.get("human_sass")
        if not isinstance(human_value, str) or not human_value:
            continue
        sass_rel = _safe_workspace_relpath(row.get("sass"), workspace_path, f"kernels[{idx}].sass")
        human_rel = _safe_workspace_relpath(human_value, workspace_path, f"kernels[{idx}].human_sass")
        out[dump_dir.joinpath(*sass_rel.parts)] = dump_dir.joinpath(*human_rel.parts)
    return out


def _snapshot_text_paths(paths: list[Path]) -> dict[Path, str | None]:
    snapshot: dict[Path, str | None] = {}
    for path in paths:
        if path not in snapshot:
            snapshot[path] = path.read_text() if path.exists() else None
    return snapshot


def _restore_text_snapshot(snapshot: dict[Path, str | None]) -> None:
    for path, text in snapshot.items():
        if text is None:
            if path.exists():
                path.unlink()
        else:
            path.write_text(text)


def _write_workspace_sources_and_human_views(
    dump_dir: Path,
    pending_text: dict[Path, str],
) -> tuple[dict[Path, str | None], list[dict[str, str]]]:
    human_by_sass = _workspace_human_views_by_sass(dump_dir)
    paths: list[Path] = list(pending_text)
    paths.extend(human_by_sass[path] for path in pending_text if path in human_by_sass)
    snapshot = _snapshot_text_paths(paths)
    refreshed: list[dict[str, str]] = []
    try:
        for path, text in pending_text.items():
            path.write_text(text)
        for path in pending_text:
            human_path = human_by_sass.get(path)
            if human_path is None:
                continue
            human_path.write_text(_text._human_text_from_qrc_text(path))
            refreshed.append(
                {
                    "sass": _path_relative_to(path, dump_dir),
                    "human_sass": _path_relative_to(human_path, dump_dir),
                }
            )
    except Exception:
        _restore_text_snapshot(snapshot)
        raise
    return snapshot, refreshed


def _path_relative_to(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _validate_workspace_text_identity(
    sass_path: Path, source_meta: dict[str, str], *, cubin_dir: str, kernel: dict,
    row: dict[str, object],
) -> None:
    # source_meta anchors provenance to the original kernel body; bin_sha256 tracks the synced bin and is
    # re-stamped per apply, source_bin_sha256 keeps the anchor
    expected = {
        "source_bin": str(row["bin"]), "source_kernel": kernel["name"],
        "source_cubin_dir": cubin_dir, "source_len": str(kernel["orig_len"]),
        "source_sha256": str(row.get("source_bin_sha256") or row["bin_sha256"]),
    }
    for key, value in expected.items():
        if source_meta.get(key) != value:
            raise ValueError(
                f"{sass_path}: qrc source metadata {key.replace('_', '-')} mismatch: "
                f"expected {value!r}, got {source_meta.get(key)!r}"
            )


def _pc_hex(pc: int) -> str:
    return f"0x{pc:x}"


def _parse_inline_meta(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for match in re.finditer(r"(?:^|[\s;])([A-Za-z_][A-Za-z0-9_]*)=([^\s;]+)", line):
        out[match.group(1)] = match.group(2)
    return out


def _sass_mnemonic(sass: str) -> str:
    head = sass.strip().rstrip(";")
    if not head:
        return ""
    if head.startswith("@"):
        parts = head.split(None, 1)
        if len(parts) == 1:
            return head
        head = parts[1].lstrip()
    return head.split(None, 1)[0].rstrip(";")


def _body_target_or_none(target: int | None, body_len: int) -> int | None:
    if target is None or target % 16 or not (0 <= target < body_len):
        return None
    return target


def _labels_by_pc(labels: dict[str, int]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for label, pc in sorted(labels.items()):
        out.setdefault(pc, []).append(label)
    return out


def _label_for_pc(labels_by_pc: dict[int, list[str]], pc: int | None) -> str | None:
    if pc is None:
        return None
    labels = labels_by_pc.get(pc)
    return labels[0] if labels else None


def _edge_record(kind: str, pc: int, target_pc: int, sass: str, target_label: str | None) -> dict[str, object]:
    return {
        "kind": kind, "pc": pc, "pc_hex": _pc_hex(pc), "target_pc": target_pc,
        "target_pc_hex": _pc_hex(target_pc), "target_label": target_label, "sass": sass,
    }


def _sorted_offset_lists(offset_lists: dict[str, list[int]]) -> dict[str, list[int]]:
    return {attr: sorted(offsets) for attr, offsets in sorted(offset_lists.items())}


def _offset_list_hex(offset_lists: dict[str, list[int]]) -> dict[str, list[str]]:
    return {attr: [_pc_hex(pc) for pc in offsets] for attr, offsets in _sorted_offset_lists(offset_lists).items()}


def _predict_plain_offset_lists_from_provenance(
    origins: list[str], attrs: list[str], original_offset_lists: dict[str, list[int]],
) -> dict[str, list[int]]:
    origin_to_new_pc: dict[int, int] = {}
    new_offsets: dict[str, list[int]] = {}
    copies = _attrs._copy_of_rows(origins, attrs)
    for idx, (origin, attr_text) in enumerate(zip(origins, attrs)):
        pc = idx * 16
        attr_items = set(_attrs._offset_attr_items(attr_text))
        if origin == "new":
            for attr in attr_items:
                new_offsets.setdefault(_common.MAP_OFFSET_ATTR_CANONICAL[attr], []).append(pc)
            # a verbatim copy joins every list its original is in (cuda-edit's Instruction::copy_of)
            for attr, offsets in original_offset_lists.items():
                if idx in copies and copies[idx] in offsets:
                    new_offsets.setdefault(attr, []).append(pc)
            continue
        origin_to_new_pc[int(origin, 0)] = pc

    expected: dict[str, list[int]] = {}
    for attr in sorted(set(original_offset_lists) | set(new_offsets)):
        moved = [
            origin_to_new_pc[old_pc]
            for old_pc in original_offset_lists.get(attr, [])
            if old_pc in origin_to_new_pc
        ]
        expected[attr] = sorted(set(moved + new_offsets.get(attr, [])))
    return expected


def _plain_offset_metadata_summary(
    cubin_path: Path, kernel_name: str, origins: list[str], attrs: list[str],
) -> dict[str, object]:
    original_offset_lists = _cuobjdump_plain_offset_lists_by_kernel(cubin_path).get(kernel_name, {})
    original_offset_lists = _sorted_offset_lists(original_offset_lists)
    expected_offset_lists = _predict_plain_offset_lists_from_provenance(origins, attrs, original_offset_lists)
    expected_offset_lists = _sorted_offset_lists(expected_offset_lists)
    return {
        "original_offset_lists": original_offset_lists,
        "original_offset_list_hex": _offset_list_hex(original_offset_lists),
        "expected_offset_lists": expected_offset_lists,
        "expected_offset_list_hex": _offset_list_hex(expected_offset_lists),
    }


def _offset_lists_by_pc(offset_lists: dict[str, list[int]]) -> dict[int, list[str]]:
    by_pc: dict[int, list[str]] = {}
    for attr, offsets in offset_lists.items():
        for pc in offsets:
            by_pc.setdefault(pc, []).append(attr)
    return {pc: sorted(attrs) for pc, attrs in by_pc.items()}


def _exit_metadata_summary(
    cubin_path: Path, kernel_name: str, origins: list[str], attrs: list[str], exit_pcs: list[int],
    offset_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    if offset_summary is None:
        offset_summary = _plain_offset_metadata_summary(cubin_path, kernel_name, origins, attrs)
    original_offset_lists = offset_summary["original_offset_lists"]
    expected_offset_lists = offset_summary["expected_offset_lists"]
    assert isinstance(original_offset_lists, dict)
    assert isinstance(expected_offset_lists, dict)
    original_exit_offsets = list(original_offset_lists.get("EXIT_INSTR_OFFSETS", []))
    expected_exit_offsets = list(expected_offset_lists.get("EXIT_INSTR_OFFSETS", []))
    instruction_exit_offsets = sorted(exit_pcs)
    matches = expected_exit_offsets == instruction_exit_offsets
    return {
        **offset_summary, "original_exit_offsets": original_exit_offsets,
        "original_exit_offset_hex": [_pc_hex(pc) for pc in original_exit_offsets],
        "expected_exit_offsets": expected_exit_offsets,
        "expected_exit_offset_hex": [_pc_hex(pc) for pc in expected_exit_offsets],
        "instruction_exit_offsets": instruction_exit_offsets,
        "instruction_exit_offset_hex": [_pc_hex(pc) for pc in instruction_exit_offsets],
        "exit_metadata_matches_instructions": matches,
    }


def _exit_mismatch_refusal(kernel: str, origins: list[str], summary: dict[str, object]) -> str:
    """The apply's refusal when the kernel's EXIT list (``_exit_metadata_summary``) would not name
    exactly its EXIT rows. It names each row as the edited text and the SASS pane's gutter do, by its
    ``[0x..]`` origin or as a [NEW] row after one, and prints no path on the server. It speaks of
    the list, never of what a row was before the edit: the input's list is the only record of that."""
    expected = set(summary["expected_exit_offsets"])
    got = set(summary["instruction_exit_offsets"])

    def where(pc: int) -> tuple[bool, str]:
        i = pc // 16
        if origins[i] != "new":
            return False, f"[{_pc_hex(int(origins[i], 0))}]"
        first, last = i, i
        while first > 0 and origins[first - 1] == "new":
            first -= 1
        while last + 1 < len(origins) and origins[last + 1] == "new":
            last += 1
        if first > 0:
            place = f" after [{_pc_hex(int(origins[first - 1], 0))}]"
        elif last + 1 < len(origins):
            place = " before the kernel's first kept row"
        else:
            place = ""                    # the kernel keeps no row
        if first == last:
            return True, f"the [NEW] row{place}"
        return True, f"[NEW] row {i - first + 1} of the {last - first + 1}{place}"

    whys, kept_rows, new_rows = [], False, False
    for pcs, says in ((got - expected, "is an EXIT that the kernel's EXIT list would not name"),
                      (expected - got, "would be named in the kernel's EXIT list and is not an EXIT")):
        for pc in sorted(pcs):
            new, row = where(pc)
            whys.append(f"{row} {says}")
            new_rows, kept_rows = new_rows or new, kept_rows or not new
    text = f"EXIT metadata mismatch in kernel {kernel}: " + "; ".join(whys) + "."
    if kept_rows:
        text += (" The list follows each kept row from where it came, so an edit cannot add a kept row to it"
                 " or take one out: type a new EXIT as a [NEW] row, and delete a row instead of changing it"
                 " into or out of an EXIT.")
    if new_rows:
        text += (" A [NEW] row is in the list when it carries the EXIT mark (attrs EXIT in a .sass.jsonl) or"
                 " copies (COPYOF=) a row the list names. A text edit and insert-sass give the mark to each"
                 " EXIT they add that copies no row.")
    return text


def _decoded_exit_pcs(words: list[int]) -> list[int]:
    return [
        idx * 16
        for idx, sass in enumerate(_text._decode_words(words))
        if _sass_mnemonic(sass).startswith("EXIT")
    ]


def _workspace_kernel_ir(
    dump_dir: Path, cubin: dict, kernel: dict, row: dict[str, object], *,
    include_instructions: bool,
) -> dict[str, object]:
    key = (str(row["cubin_dir"]), str(row["kernel"]))
    _project._reject_kernel_level_access_to_replaced_cubin(dump_dir, cubin, action="workspace verification")
    bin_rel = PurePosixPath(str(row["bin"]))
    sass_rel = PurePosixPath(str(row["sass"]))
    bin_path = dump_dir.joinpath(*bin_rel.parts)
    sass_path = dump_dir.joinpath(*sass_rel.parts)
    if not sass_path.exists():
        raise ValueError(f"{sass_path}: missing workspace SASS source")
    if not bin_path.exists():
        raise ValueError(f"{bin_path}: missing workspace kernel bin")

    templates, labels, lines, source_meta = _jsonl._read_qrc_text(sass_path)
    if not templates:
        raise ValueError(f"{sass_path}: missing sass_isa template records")
    words, origins, attrs, parsed_source_meta = _jsonl._read_text_program_with_meta(sass_path)
    source_meta = parsed_source_meta or source_meta
    _validate_workspace_text_identity(sass_path, source_meta, cubin_dir=key[0], kernel=kernel, row=row)
    _changes._validate_text_provenance(origins, attrs, source_meta)
    if len(lines) != len(words):
        raise ValueError(f"{sass_path}: internal parse mismatch: {len(lines)} text lines, {len(words)} words")

    current_bytes = _files._cached_file(bin_path)[1]
    assembled_bytes = _tools._instruction_bytes(words)
    body_len = len(words) * 16
    decoded = _text._decode_words(words)
    allow_undecoded = source_meta.get(_common.QRC_INTERNAL_ALLOW_UNDECODED_META) == "1"
    # nvdisasm runs lazily on the first row needing its text (~300 ms a status-only IR never pays)
    _nv_lazy: dict = {}

    def _nv_text(pc: int) -> str:
        if allow_undecoded:
            return ""
        if "by_pc" not in _nv_lazy:
            _nv_lazy["by_pc"] = _jsonl.nvdisasm_words_by_pc(words)
        return _nv_lazy["by_pc"].get(pc, "")
    by_pc = _labels_by_pc(labels)
    offset_summary = _plain_offset_metadata_summary(dump_dir / key[0] / "cubin.cubin", kernel["name"], origins, attrs)
    expected_offset_lists = offset_summary["expected_offset_lists"]
    assert isinstance(expected_offset_lists, dict)
    expected_offset_lists_by_pc = _offset_lists_by_pc(expected_offset_lists)
    edges: list[dict[str, object]] = []
    instructions: list[dict[str, object]] = []
    mnemonic_counts: dict[str, int] = {}
    exit_pcs: list[int] = []
    new_instruction_pcs: list[int] = []
    moved_instruction_count = 0

    for idx, ((pc, line), word, origin, attr_text, decoded_sass) in enumerate(
        zip(lines, words, origins, attrs, decoded)
    ):
        source_sass = line.split(";;", 1)[0].strip()
        metadata = _parse_inline_meta(line)
        nv_sass = _nv_text(pc) if include_instructions else ""
        mnemonic = _sass_mnemonic(source_sass or decoded_sass or nv_sass or _nv_text(pc))
        mnemonic_counts[mnemonic] = mnemonic_counts.get(mnemonic, 0) + 1
        label_names = by_pc.get(pc, [])
        attr_items = [item for item in re.split(r"[,+]", attr_text) if item]

        if origin == "new":
            new_instruction_pcs.append(pc)
        elif int(origin, 0) != pc:
            moved_instruction_count += 1
        if mnemonic.startswith("EXIT"):
            exit_pcs.append(pc)

        branch_target_pc: int | None = None
        if _common.PCREL_RE.match(source_sass):
            label_target = _jsonl._branch_label_target(source_sass, labels)
            if label_target is not None:
                _label_sass, branch_target_pc = label_target
            else:
                branch_target_pc = _body_target_or_none(_jsonl._branch_target(source_sass, pc), body_len)
                if branch_target_pc is None:
                    branch_target_pc = _body_target_or_none(_jsonl._branch_target(decoded_sass, pc), body_len)
                if branch_target_pc is None:
                    branch_target_pc = _body_target_or_none(
                        _jsonl._absolute_pcrel_target(nv_sass or _nv_text(pc)),
                        body_len)
            if branch_target_pc is not None:
                if _common.BSSY_RE.match(source_sass):
                    edge_kind = "bssy"
                elif mnemonic.startswith("CALL.REL"):
                    edge_kind = "call_rel"
                else:
                    edge_kind = "branch"
                edges.append(
                    _edge_record(edge_kind, pc, branch_target_pc, source_sass, _label_for_pc(by_pc, branch_target_pc))
                )

        ret_target_pc: int | None = None
        if _common.RET_REL_RE.match(source_sass):
            ret_target_pc = _jsonl._ret_rel_label_target(source_sass, labels)
            if ret_target_pc is None:
                ret_target_pc = _body_target_or_none(_jsonl._ret_rel_target_from_text(source_sass, pc), body_len)
            if ret_target_pc is None:
                ret_target_pc = _body_target_or_none(_jsonl._ret_rel_target_from_text(decoded_sass, pc), body_len)
            if ret_target_pc is None:
                ret_target_pc = _body_target_or_none(
                    _jsonl._ret_rel_target_from_text(nv_sass or _nv_text(pc), pc),
                    body_len)
            if ret_target_pc is not None:
                edges.append(_edge_record("ret_rel", pc, ret_target_pc, source_sass, _label_for_pc(by_pc, ret_target_pc)))

        indirect_target_pcs: list[int] = []
        indirect = metadata.get("indirect_targets")
        if indirect:
            for target_label in [item for item in indirect.split(",") if item]:
                if target_label not in labels:
                    raise ValueError(f"{sass_path}: unresolved indirect target label {target_label!r} at pc 0x{pc:x}")
                target_pc = labels[target_label]
                indirect_target_pcs.append(target_pc)
                edges.append(_edge_record("indirect", pc, target_pc, source_sass, target_label))

        if include_instructions:
            inst: dict[str, object] = {
                "index": idx, "pc": pc, "pc_hex": _pc_hex(pc), "word": f"{word:032x}",
                "sass": source_sass, "decoded": decoded_sass, "nvdisasm": nv_sass,
                "mnemonic": mnemonic, "origin": origin, "attrs": attr_items, "labels": label_names,
                "metadata_offset_lists": expected_offset_lists_by_pc.get(pc, []),
            }
            if branch_target_pc is not None:
                inst["target_pc"] = branch_target_pc
                inst["target_pc_hex"] = _pc_hex(branch_target_pc)
                inst["target_label"] = _label_for_pc(by_pc, branch_target_pc)
            if ret_target_pc is not None:
                inst["ret_target_pc"] = ret_target_pc
                inst["ret_target_pc_hex"] = _pc_hex(ret_target_pc)
                inst["ret_target_label"] = _label_for_pc(by_pc, ret_target_pc)
            if indirect_target_pcs:
                inst["indirect_target_pcs"] = indirect_target_pcs
                inst["indirect_target_pc_hex"] = [_pc_hex(target) for target in indirect_target_pcs]
            instructions.append(inst)

    labels_json = [
        {"name": label, "pc": pc, "pc_hex": _pc_hex(pc)}
        for pc, labels_at_pc in sorted(by_pc.items())
        for label in labels_at_pc
    ]
    changed = assembled_bytes != current_bytes
    exit_summary = _exit_metadata_summary(
        dump_dir / key[0] / "cubin.cubin", kernel["name"], origins, attrs, exit_pcs,
        offset_summary=offset_summary,
    )
    report: dict[str, object] = {
        "id": f"{key[0]}:{key[1]}",
        "cubin_idx": cubin["idx"],
        "cubin_dir": key[0],
        "sm": cubin.get("sm"),
        "kernel": key[1],
        "bin": str(bin_rel),
        "sass": str(sass_rel),
        "ir": str(PurePosixPath(key[0]) / f"{sass_path.stem}.qrcir.json"),
        "workspace_instruction_count": row["instruction_count"],
        "current_instruction_count": len(current_bytes) // 16,
        "instruction_count": len(words),
        "current_sha256": _tools._sha256_bytes(current_bytes),
        "workspace_source_sha256": str(row["bin_sha256"]),
        "assembled_sha256": _tools._sha256_bytes(assembled_bytes),
        "current_bin_matches_workspace_source": _tools._sha256_bytes(current_bytes) == str(row["bin_sha256"]),
        "changed": changed,
        "size_delta": len(assembled_bytes) - len(current_bytes),
        "label_count": len(labels_json),
        "labels": labels_json,
        "edge_count": len(edges),
        "edges": edges,
        **exit_summary,
        "exit_pcs": exit_pcs,
        "exit_pc_hex": [_pc_hex(pc) for pc in exit_pcs],
        "new_instruction_count": len(new_instruction_pcs),
        "new_instruction_pcs": new_instruction_pcs,
        "new_instruction_pc_hex": [_pc_hex(pc) for pc in new_instruction_pcs],
        # rows awaiting the scheduler assemble here with a provisional word
        "sched_pending_instruction_count": sum(
            1 for attr_text in attrs if _attrs._attrs_have_sched_pending(attr_text)
        ),
        "moved_instruction_count": moved_instruction_count,
        "mnemonic_counts": dict(sorted(mnemonic_counts.items())),
        "source_meta": source_meta,
    }
    if include_instructions:
        report["instructions"] = instructions
    return report


def _workspace_ir_report(dump_dir: Path, *, include_instructions: bool) -> dict[str, object]:
    manifest = _project._load_dump_manifest(dump_dir)
    workspace = _load_workspace_manifest(dump_dir)
    _project._validate_manifest_input_current(dump_dir)
    manifest_by_key, workspace_by_key = _matched_workspace_keys(dump_dir, manifest, workspace)

    rows = [
        _workspace_kernel_ir(
            dump_dir, manifest_by_key[key][0], manifest_by_key[key][1], workspace_by_key[key],
            include_instructions=include_instructions,
        )
        for key in sorted(workspace_by_key)
    ]
    changed = [str(row["id"]) for row in rows if row["changed"]]
    return {
        "format": "qrc-workspace-ir-v1",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dump_dir": str(dump_dir), "workspace": str(dump_dir / _common.WORKSPACE_MANIFEST_NAME),
        "kernel_count": len(rows), "changed_kernel_count": len(changed), "changed_kernels": changed,
        "instruction_count": sum(int(row["instruction_count"]) for row in rows),
        "edge_count": sum(int(row["edge_count"]) for row in rows),
        "new_instruction_count": sum(int(row["new_instruction_count"]) for row in rows),
        "rows": rows,
    }


def _verify_workspace_ir_expectations(report: dict[str, object], args: argparse.Namespace, *, emit: bool) -> None:
    changed_kernels = set(str(item) for item in report["changed_kernels"])
    if args.expect_changed_kernels is not None:
        _changes._expect_ids("--expect-changed-kernels", "workspace changed kernels", changed_kernels,
                    args.expect_changed_kernels, report["dump_dir"], emit=print if emit else None)
    if args.fail_if_empty and not changed_kernels:
        raise ValueError(f"{report['dump_dir']}: no workspace SASS changes")


def _verify_recipe_changed_kernel_expectation(report: dict[str, object], args: argparse.Namespace) -> None:
    expect_kernels = getattr(args, "expect_changed_kernels", None)
    if expect_kernels is None:
        return
    edited_values = report.get("edited_kernels")
    if not isinstance(edited_values, list):
        raise ValueError(f"{report.get('dump_dir', '<unknown>')}: recipe report has malformed edited_kernels")
    edited = {str(item) for item in edited_values}
    _changes._expect_ids("--expect-changed-kernels", "recipe-edited kernels", edited, expect_kernels,
                report["dump_dir"], emit=None)


# call-time imports at the bottom break the cycles
from kerneltools import sass_verbs as _sass_verbs  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import session as _session  # noqa: E402
