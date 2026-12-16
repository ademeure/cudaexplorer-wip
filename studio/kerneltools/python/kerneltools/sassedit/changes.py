"""Provenance validation, map remaps, dump preflight and the change report."""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path
from kerneltools.sassedit import session as _session

_S = _session.current


def _validate_text_provenance(origins: list[str], attrs: list[str], source_meta: dict[str, str]) -> None:
    """An apply validates one program 13 times (0.15 s at 4,000 rows), so accepted inputs are memoised;
    refusals never."""
    key = (tuple(origins), tuple(attrs), tuple(sorted(source_meta.items())))
    ok = _S().provenance_ok
    if key in ok:
        return
    _validate_text_provenance_uncached(origins, attrs, source_meta)
    ok[key] = None
    while len(ok) > _PROVENANCE_OK_MAX:
        ok.pop(next(iter(ok)))


# a handful of programs is all one process works on at once
_PROVENANCE_OK_MAX = 16
# a dead-run fold's predecessor mark (junction.JUNCTION): floor, yield, the run's old stall sum and hints
_JUNCTION_RE = r"JUNCTION=\d+:[01]:\d+:\d+"


def _validate_text_provenance_uncached(origins: list[str], attrs: list[str], source_meta: dict[str, str]) -> None:
    source_len: int | None = None
    if "source_len" in source_meta:
        try:
            source_len = int(source_meta["source_len"], 0)
        except ValueError as exc:
            raise ValueError(f"text source metadata has bad source-len `{source_meta['source_len']}`") from exc
        if source_len < 0:
            raise ValueError(f"text source metadata has negative source-len `{source_meta['source_len']}`")

    seen: dict[int, int] = {}
    for idx, (origin, attr_text) in enumerate(zip(origins, attrs)):
        attr_items = _attrs._attr_items(attr_text)
        if origin == "new":
            # SCHED, BRTGT= and SRC= are workspace state, not offset lists. BRTGT= and SRC= are legal on
            # origin=new rows only; SCHED also marks a changed row awaiting regeneration
            plain_items: list[str] = []
            brtgt_seen = False
            src_seen = False
            copyof_seen = False
            for item in attr_items:
                if re.fullmatch(r"AUTOSEAM=\d+:[0-9]+:[0-9a-f]{32}|AUTOSEAM_END=\d+", item):
                    continue  # transaction-local; removed before serialization
                if re.fullmatch(_JUNCTION_RE, item):
                    continue  # a dead-run fold's mark, which apply-project's settle removes
                if re.fullmatch(_common.QRC_RAW_ATTR_PREFIX + r"[0-9a-f]{32}", item):
                    continue  # raw word lock (INLINE_SASS_RAW.md); origin=new only
                if item.startswith(_common.QRC_COPYOF_ATTR_PREFIX):
                    # the dual copy's map; origin=new only
                    if _attrs._copyof_value(item) is None:
                        raise ValueError(f"instruction {idx}: bad copy-origin attr `{item}`; "
                                         f"want {_common.QRC_COPYOF_ATTR_PREFIX}0x<origin>, "
                                         "16-byte aligned, lowercase hex")
                    if source_len is not None and _attrs._copyof_value(item) >= source_len:
                        raise ValueError(f"instruction {idx}: copy origin 0x{_attrs._copyof_value(item):x} "
                                         f"is past the source body (0x{source_len:x})")
                    if copyof_seen:
                        raise ValueError(
                            f"instruction {idx}: duplicate {_common.QRC_COPYOF_ATTR_PREFIX} attr")
                    copyof_seen = True
                    continue
                if item in (_common.QRC_SCHED_PENDING_ATTR, _common.QRC_SCHED_PIN_ATTR,
                            _common.QRC_SCHED_PIN_STALL_ATTR, _common.QRC_SCHED_PIN_BAR_ATTR,
                            _common.QRC_NOSEAM_ATTR, _common.QRC_REUSE_AUTO_ATTR, "ELIDE", "REQUIRED", "CLOCK_START",
                            "CLOCK_END") or item in _common.QRC_YIELD_PREF_ATTRS:
                    continue
                if item.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX):
                    if brtgt_seen:
                        raise ValueError(
                            f"instruction {idx}: duplicate {_common.QRC_BRANCH_TARGET_ATTR_PREFIX} attr"
                        )
                    brtgt_seen = True
                    body = item[len(_common.QRC_BRANCH_TARGET_ATTR_PREFIX):]
                    if body.startswith("@"):
                        # rel form (D21): `@<delta>:<sha8>`, a nonzero row delta and the target's text
                        # fingerprint
                        delta_s, sep, sha8 = body[1:].partition(":")
                        ok = bool(sep) and len(sha8) == 8 and all(c in "0123456789abcdef" for c in sha8)
                        try:
                            ok = ok and int(delta_s, 10) != 0
                        except ValueError:
                            ok = False
                        if not ok:
                            raise ValueError(f"instruction {idx}: bad branch-target attr `{item}`")
                        continue
                    value = _project._parse_map_uint(body, 32)
                    if value is None or value % 16:
                        raise ValueError(f"instruction {idx}: bad branch-target attr `{item}`")
                    continue
                if _jtcopy.is_new_row_marker(item):
                    _jtcopy.check_marker(item, idx)   # a copy's jump table (jtcopy.py)
                    continue
                if _jtcopy.is_origin_row_marker(item):
                    raise ValueError(f"instruction {idx}: `{item}` names a run an input BRX "
                                     f"reads; it is only valid on an original row")
                if item.startswith(_common.QRC_SRC_ATTR_PREFIX):
                    if src_seen:
                        raise ValueError(
                            f"instruction {idx}: duplicate {_common.QRC_SRC_ATTR_PREFIX} attr"
                        )
                    src_seen = True
                    if (_attrs._SRC_ATTR_VALUE_RE.match(item[len(_common.QRC_SRC_ATTR_PREFIX):]) is None
                            and _attrs._attrs_src_origin(item) is None):
                        raise ValueError(
                            f"instruction {idx}: bad source-tag attr `{item}`; want "
                            f"{_common.QRC_SRC_ATTR_PREFIX}<line> or {_common.QRC_SRC_ATTR_PREFIX}<line>:<file> "
                            "(line >= 1; file a plain basename, charset [A-Za-z0-9._-])"
                        )
                    continue
                plain_items.append(item)
            _attrs._canonical_offset_attrs(plain_items, f"instruction {idx}")
            continue
        for item in attr_items:
            if _jtcopy.is_origin_row_marker(item):
                _jtcopy.check_marker(item, idx)       # a declared run (jtcopy.py)
        if any(item not in (_common.QRC_SCHED_PENDING_ATTR, _common.QRC_SCHED_PIN_ATTR,
                            _common.QRC_SCHED_PIN_STALL_ATTR, _common.QRC_SCHED_PIN_BAR_ATTR,
                            _common.QRC_NOSEAM_ATTR, _common.QRC_REUSE_AUTO_ATTR, "ELIDE", "REQUIRED", "CLOCK_START",
                            "CLOCK_END") and item not in _common.QRC_YIELD_PREF_ATTRS
               and not _jtcopy.is_origin_row_marker(item) and not re.fullmatch(_JUNCTION_RE, item)
               for item in attr_items):
            raise ValueError(
                f"instruction {idx}: attrs are only valid on origin=new instructions "
                f"(except the {_common.QRC_SCHED_PENDING_ATTR}/{_common.QRC_SCHED_PIN_ATTR}/"
                f"{_common.QRC_NOSEAM_ATTR} markers on a changed row), "
                f"got origin={origin}"
            )
        parsed = _project._parse_map_uint(origin, 32)
        if parsed is None:
            raise ValueError(f"instruction {idx}: bad origin `{origin}`")
        if parsed % 16:
            raise ValueError(f"instruction {idx}: origin 0x{parsed:x} is not 16-byte aligned")
        if source_len is not None and parsed >= source_len:
            raise ValueError(
                f"instruction {idx}: origin 0x{parsed:x} is past the source body (0x{source_len:x})"
            )
        if parsed in seen:
            raise ValueError(
                f"instruction {idx}: duplicate origin 0x{parsed:x} "
                f"(already used by instruction {seen[parsed]})"
            )
        seen[parsed] = idx


def _map_jump_table_header(parts: list[str], map_label: str, line_no: int,
                           seen: dict[str, int], *, new_len: int | None = None,
                           orig_len: int | None = None):
    """A ``jtcopy`` / ``jtcopy-offset`` / ``jtrun`` header line (cudaparsers EDITING.md 4d), checked
    as cuda-edit checks it and against the bodies' lengths when given; ``jtcopy-offset`` at most once."""
    where = f"{map_label}: map line {line_no}"
    got = _jumptables.parse_map_line(parts, where)
    if got[0] == "jtcopy-offset":
        if "jtcopy-offset" in seen:
            raise ValueError(f"{where}: duplicate jtcopy-offset header (previous line "
                             f"{seen['jtcopy-offset']})")
        seen["jtcopy-offset"] = line_no
    if got[0] in ("jtcopy", "jtrun") and orig_len is not None and got[1] >= orig_len:
        raise ValueError(f"{where}: {got[0]} BRX 0x{got[1]:x} is past the original body "
                         f"(0x{orig_len:x})")
    if got[0] == "jtcopy" and new_len is not None:
        past = [v for v in [got[2]] + list(got[3]) if v >= new_len]
        if past:
            raise ValueError(f"{where}: jtcopy offset 0x{past[0]:x} is past the new body "
                             f"(0x{new_len:x})")
    return got


def _parse_map_remap_text(map_text: str, map_label: str, new_len: int, orig_len: int) -> dict[int, int]:
    if new_len % 16:
        raise ValueError(f"{map_label}: kernel body length is not a multiple of 16")
    expected_entries = new_len // 16
    mapping: dict[int, int] = {}
    instr_lines: list[tuple[int, str]] = []
    resource_header_lines: dict[str, int] = {}
    for raw_line_no, raw in enumerate(map_text.splitlines()):
        line_no = raw_line_no + 1
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        head = parts[0]
        if head in _common.MAP_RESOURCE_HEADERS:
            if head in resource_header_lines:
                raise ValueError(
                    f"{map_label}: map line {line_no}: duplicate {head} header "
                    f"(previous line {resource_header_lines[head]})"
                )
            resource_header_lines[head] = line_no
            if len(parts) < 2:
                raise ValueError(f"{map_label}: map line {line_no}: {head} needs a value")
            if len(parts) > 2:
                raise ValueError(
                    f"{map_label}: map line {line_no}: {head} has unexpected extra token `{parts[2]}`"
                )
            bits = 64 if head == "shared" else 32
            value = _project._parse_map_uint(parts[1], bits)
            if value is None:
                raise ValueError(f"{map_label}: map line {line_no}: bad {head} value `{parts[1]}`")
            continue
        if head in _jumptables.MAP_HEADS:
            _map_jump_table_header(parts, map_label, line_no, resource_header_lines,
                                   new_len=new_len, orig_len=orig_len)
            continue
        instr_lines.append((line_no, line))
    if len(instr_lines) != expected_entries:
        raise ValueError(
            f"{map_label}: map has {len(instr_lines)} instruction entries but body has {expected_entries} instructions"
        )
    for entries, (line_no, line) in enumerate(instr_lines):
        parts = line.split()
        head = parts[0]
        new_pc = entries * 16
        if head == "new":
            _attrs._map_new_row_attrs(parts[1:], f"{map_label}: map line {line_no}", orig_len=orig_len)
            continue
        if len(parts) > 1:
            raise ValueError(
                f"{map_label}: map line {line_no}: moved instruction origin cannot have extra token `{parts[1]}`"
            )
        origin = _project._parse_map_uint(head, 32)
        if origin is None:
            raise ValueError(f"{map_label}: map line {line_no}: bad origin `{head}`")
        if origin % 16:
            raise ValueError(f"{map_label}: map line {line_no}: origin 0x{origin:x} is not 16-byte aligned")
        if origin >= orig_len:
            raise ValueError(
                f"{map_label}: map line {line_no}: origin 0x{origin:x} is past the original body (0x{orig_len:x})"
            )
        if origin in mapping:
            raise ValueError(f"{map_label}: map line {line_no}: duplicate origin 0x{origin:x}")
        mapping[origin] = new_pc
    return mapping


def _parse_map_remap(map_path: Path, new_len: int, orig_len: int) -> dict[int, int]:
    return _parse_map_remap_text(map_path.read_text(), str(map_path), new_len, orig_len)


def _validate_indirect_branch_mapping_safety(
    map_path: Path, mapping: dict[int, int], records: list[tuple[int, list[int]]],
) -> None:
    """Refuse a map that keeps an indirect branch but drops a target: cuda-edit rewrites moved tables
    (jumptable.rs), but a deleted target has no new pc to write."""
    for branch, targets in records:
        new_branch = mapping.get(branch)
        if new_branch is None:
            continue
        for target in targets:
            if mapping.get(target) is None:
                raise ValueError(
                    f"{map_path}: indirect branch at 0x{branch:x} survives at 0x{new_branch:x}, "
                    f"but its jump-table target 0x{target:x} is deleted or unmapped; the table "
                    "entry would land on the wrong row. Keep the target row (a NOP there is "
                    "harmless), or delete the indirect branch too"
                )


def _validate_indirect_branch_map_safety(dump_dir: Path) -> None:
    indirect_by_cubin: dict[str, dict[str, list[tuple[int, list[int]]]]] = {}
    for cubin_dir, cdir, kernel, bin_name, map_path in _project._iter_existing_kernel_maps(dump_dir):
        if cubin_dir not in indirect_by_cubin:
            indirect_by_cubin[cubin_dir] = _project._parse_indirect_branch_targets(cdir / "cubin.cubin")
        records = indirect_by_cubin[cubin_dir].get(kernel["name"], [])
        if not records:
            continue
        bin_path = cdir / bin_name
        mapping = _parse_map_remap(map_path, bin_path.stat().st_size, kernel["orig_len"])
        _validate_indirect_branch_mapping_safety(map_path, mapping, records)


def _validate_dump_map_syntax(dump_dir: Path) -> None:
    manifest = _project._load_dump_manifest(dump_dir)
    for cubin in manifest.get("cubins", []):
        cdir = dump_dir / cubin["dir"]
        expected_bins: set[Path] = set()
        expected_maps: set[Path] = set()
        expected_sass: set[Path] = set()
        for kernel in cubin.get("kernels", []):
            bin_name = kernel["bin"]
            stem = bin_name.removesuffix(".bin")
            bin_path = cdir / bin_name
            expected_bins.add(bin_path)
            expected_sass.add(cdir / _project._workspace_sass_name(stem))
            if not bin_path.exists():
                raise ValueError(f"{bin_path}: missing kernel bin")
            new_len = bin_path.stat().st_size
            if new_len % 16:
                raise ValueError(f"{bin_path}: kernel body length is not a multiple of 16")
            map_path = cdir / f"{stem}.map"
            expected_maps.add(map_path)
            if not map_path.exists():
                orig_len = int(kernel["orig_len"])
                if new_len != orig_len:
                    raise ValueError(
                        f"{bin_path}: changed length ({orig_len} -> {new_len} bytes) "
                        f"but has no {stem}.map; a length-changing edit needs a provenance map"
                    )
                continue
            _parse_map_remap(map_path, new_len, int(kernel["orig_len"]))
        for extra_bin in sorted(cdir.glob("*.bin")):
            if extra_bin not in expected_bins:
                expected = ", ".join(path.name for path in sorted(expected_bins)) or "(none)"
                raise ValueError(
                    f"{extra_bin}: kernel bin does not correspond to a kernel in manifest; "
                    f"expected one of: {expected}"
                )
        for extra_map in sorted(cdir.glob("*.map")):
            if extra_map not in expected_maps:
                expected = ", ".join(path.name for path in sorted(expected_maps)) or "(none)"
                raise ValueError(
                    f"{extra_map}: provenance map does not correspond to a kernel in manifest; "
                    f"expected one of: {expected}"
                )
        for extra_sass in _project._workspace_source_candidates(cdir):
            if extra_sass not in expected_sass:
                expected = ", ".join(path.name for path in sorted(expected_sass)) or "(none)"
                raise ValueError(
                    f"{extra_sass}: SASS file does not correspond to a kernel in manifest; "
                    f"expected one of: {expected}"
                )


def _run_dump_preflight(args: argparse.Namespace, dump_dir: Path) -> None:
    _project._validate_whole_cubin_replacements(dump_dir, force=bool(getattr(args, "force", False)))
    if not args.skip_map_identity_check:
        _project._validate_map_identities(dump_dir)
    if not args.skip_map_syntax_check:
        _validate_dump_map_syntax(dump_dir)
    if not args.skip_indirect_branch_safety_check:
        _validate_indirect_branch_map_safety(dump_dir)


def _parse_expected_id_set(value: str, option: str) -> set[str]:
    return set(_project._parse_csv_list(value, option, "ids"))


def _expect_ids(option: str, noun: str, actual: set[str], raw: str, dump_dir: object, *, emit) -> None:
    """The one --expect-* id-set gate: compare the parsed ``raw`` to ``actual`` and hand the verified
    line to ``emit`` (print, list.append, or None). Kernel-name lists keep their own gate."""
    expected = _parse_expected_id_set(raw, option)
    if actual != expected:
        expected_text = ",".join(sorted(expected)) or "-"
        got_text = ",".join(sorted(actual)) or "-"
        raise ValueError(f"{dump_dir}: expected {noun} {expected_text}, got {got_text}")
    if emit is not None:
        emit(f"verified {noun} {','.join(sorted(expected)) or '-'}")


def _map_change_summary_from_text(map_text: str, path_text: str) -> dict[str, object]:
    headers: dict[str, int] = {}
    header_lines: dict[str, int] = {}
    moved_count = 0
    new_count = 0
    new_attrs: set[str] = set()
    jt_counts: dict[str, int] = {}
    for raw_line_no, raw in enumerate(map_text.splitlines()):
        line_no = raw_line_no + 1
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        head = parts[0]
        if head in _common.MAP_RESOURCE_HEADERS:
            if head in header_lines:
                raise ValueError(
                    f"{path_text}: map line {line_no}: duplicate {head} header "
                    f"(previous line {header_lines[head]})"
                )
            header_lines[head] = line_no
            if len(parts) < 2:
                raise ValueError(f"{path_text}: map line {line_no}: {head} needs a value")
            if len(parts) > 2:
                raise ValueError(
                    f"{path_text}: map line {line_no}: {head} has unexpected extra token `{parts[2]}`"
                )
            bits = 64 if head == "shared" else 32
            value = _project._parse_map_uint(parts[1], bits)
            if value is None:
                raise ValueError(f"{path_text}: map line {line_no}: bad {head} value `{parts[1]}`")
            headers[head] = value
        elif head in _jumptables.MAP_HEADS:
            got = _map_jump_table_header(parts, path_text, line_no, header_lines)
            jt_counts[got[0]] = jt_counts.get(got[0], 0) + 1
        elif head == "new":
            canonical_attrs = _attrs._map_new_row_attrs(parts[1:], f"{path_text}: map line {line_no}")
            new_count += 1
            new_attrs.update(canonical_attrs)
        else:
            moved_count += 1
    return {
        "path": path_text, "headers": headers, "moved_count": moved_count, "new_count": new_count,
        # only a map that declares them: jump-table copies and runs (EDITING.md 4d)
        **({"jump_table_copies": jt_counts.get("jtcopy", 0),
            "jump_table_runs": jt_counts.get("jtrun", 0)} if jt_counts else {}),
        "new_attrs": sorted(new_attrs),
    }


def _map_change_summary(map_path: Path) -> dict[str, object]:
    # the summary embeds the path it was read from
    ck, data = _files._cached_file(map_path)
    key = ("map_summary", ck[2], str(map_path))
    hit = _files._derived_get(key)
    if hit is None:
        hit = _map_change_summary_from_text(data.decode(), str(map_path))
        _files._derived_put(key, hit)
    return copy.deepcopy(hit)


def _kernel_change_kind(code_changed: bool, map_present: bool, map_summary: dict[str, object] | None) -> str:
    if code_changed and map_present:
        return "kernel-code-with-map"
    if code_changed:
        return "kernel-code"
    headers = map_summary.get("headers", {}) if map_summary else {}
    if headers:
        return "resource-only-map"
    return "metadata-map"


def _dump_change_report(dump_dir: Path, *, force: bool = False) -> dict[str, object]:
    manifest = _project._load_dump_manifest(dump_dir)
    originals = _project._dump_manifest_input_cubins(dump_dir, manifest, force=force)
    rows: list[dict[str, object]] = []
    for cubin in manifest.get("cubins", []):
        cubin_dir = cubin["dir"]
        cdir = dump_dir / cubin_dir
        original = originals.get(cubin_dir)
        if original is None:
            raise ValueError(f"{dump_dir / 'manifest.json'}: input no longer has cubin dir {cubin_dir!r}")
        original_payload = original["payload"]
        if not isinstance(original_payload, bytes):
            raise ValueError(f"{dump_dir / 'manifest.json'}: internal original cubin payload error")
        cubin_path = cdir / "cubin.cubin"
        current_payload = _files._cached_file(cubin_path)[1]
        if current_payload != original_payload:
            inspected = _cubins._inspect_raw_cubin(cubin_path)
            manifest_kernels = [kernel["name"] for kernel in cubin.get("kernels", [])]
            active_kernels = _project._kernel_names_from_inspected_cubin(inspected, cubin_path)
            rows.append(
                {
                    "kind": "cubin", "id": cubin_dir, "cubin_idx": cubin["idx"],
                    "cubin_dir": cubin_dir, "change": "whole-cubin", "sm": cubin.get("sm"),
                    "active_sm": inspected.get("sm"), "active_kernels": active_kernels,
                    **_project._kernel_set_diff(manifest_kernels, active_kernels),
                    "original_size": len(original_payload), "current_size": len(current_payload),
                    "size_delta": len(current_payload) - len(original_payload),
                    "original_sha256": _tools._sha256_bytes(original_payload),
                    "current_sha256": _tools._sha256_bytes(current_payload),
                }
            )
            continue
        original_kernels = original["kernels"]
        if not isinstance(original_kernels, dict):
            raise ValueError(f"{dump_dir / 'manifest.json'}: internal original kernel payload error")
        for kernel in cubin.get("kernels", []):
            name = kernel["name"]
            original_body = original_kernels.get(name)
            if original_body is None:
                raise ValueError(
                    f"{dump_dir / 'manifest.json'}: input cubin {cubin['idx']} no longer contains manifest kernel "
                    f"{name!r}; re-dump before inspecting changes"
                )
            bin_path = cdir / kernel["bin"]
            current_body = _files._cached_file(bin_path)[1]
            map_path = cdir / f"{kernel['bin'].removesuffix('.bin')}.map"
            code_changed = current_body != original_body
            map_present = map_path.exists()
            if not code_changed and not map_present:
                continue
            map_summary = _map_change_summary(map_path) if map_present else None
            rows.append(
                {
                    "kind": "kernel", "id": f"{cubin_dir}:{name}", "cubin_idx": cubin["idx"],
                    "cubin_dir": cubin_dir, "kernel": name, "bin": f"{cubin_dir}/{kernel['bin']}",
                    "change": _kernel_change_kind(code_changed, map_present, map_summary),
                    "code_changed": code_changed, "map_present": map_present, "map": map_summary,
                    "original_size": len(original_body), "current_size": len(current_body),
                    "size_delta": len(current_body) - len(original_body),
                    "original_sha256": _tools._sha256_bytes(original_body),
                    "current_sha256": _tools._sha256_bytes(current_body),
                }
            )
    changed_cubins = [str(row["id"]) for row in rows if row["kind"] == "cubin"]
    changed_kernels = [str(row["id"]) for row in rows if row["kind"] == "kernel"]
    return {
        "dump_dir": str(dump_dir), "changed_cubins": changed_cubins,
        "changed_kernels": changed_kernels, "change_count": len(rows), "rows": rows,
    }


def _verify_change_expectations(report: dict[str, object], args: argparse.Namespace, *, emit: bool = True) -> None:
    changed_cubins = set(str(item) for item in report["changed_cubins"])
    changed_kernels = set(str(item) for item in report["changed_kernels"])
    verified_messages: list[str] = []
    expect_cubins = getattr(args, "expect_changed_cubins", None)
    if expect_cubins is not None:
        _expect_ids("--expect-changed-cubins", "changed cubins", changed_cubins, expect_cubins,
                    report["dump_dir"], emit=verified_messages.append)
    expect_kernels = getattr(args, "expect_changed_kernels", None)
    if expect_kernels is not None:
        _expect_ids("--expect-changed-kernels", "changed kernels", changed_kernels, expect_kernels,
                    report["dump_dir"], emit=verified_messages.append)
    if args.fail_if_empty and not changed_cubins and not changed_kernels:
        raise ValueError(f"{report['dump_dir']}: no changed cubins or kernels")
    if emit:
        for message in verified_messages:
            _session.emit(message)


def _has_change_expectations(args: argparse.Namespace) -> bool:
    return (
        getattr(args, "expect_changed_cubins", None) is not None
        or getattr(args, "expect_changed_kernels", None) is not None
        or bool(getattr(args, "fail_if_empty", False))
    )


def _run_change_expectation_preflight(args: argparse.Namespace, dump_dir: Path) -> None:
    if not _has_change_expectations(args):
        return
    report = _dump_change_report(dump_dir, force=bool(getattr(args, "force", False)))
    _verify_change_expectations(report, args)


def cmd_changes(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    try:
        _project._run_session_preflight(args, dump_dir)
        _run_dump_preflight(args, dump_dir)
        report = _dump_change_report(dump_dir, force=bool(getattr(args, "force", False)))
        _verify_change_expectations(report, args, emit=not args.json)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    if args.json:
        _common.emit_json(report, indent=2)
        return 0
    changed_cubins = report["changed_cubins"]
    changed_kernels = report["changed_kernels"]
    assert isinstance(changed_cubins, list)
    assert isinstance(changed_kernels, list)
    _session.emit(f"changed cubins: {','.join(changed_cubins) or '-'}")
    _session.emit(f"changed kernels: {','.join(changed_kernels) or '-'}")
    if not report["rows"]:
        _session.emit("no changes detected")
        return 0
    _print_change_report_summary(report)
    _print_change_rows_table(report)
    return 0


def _count_text(counts: Counter[str]) -> str:
    return ",".join(f"{key}:{counts[key]}" for key in sorted(counts)) or "-"


def _change_report_summary_text(report: dict[str, object]) -> str:
    rows = [row for row in report.get("rows", []) if isinstance(row, dict)]
    touched_cubins = {str(row.get("cubin_dir")) for row in rows if row.get("cubin_dir") is not None}
    change_counts = Counter(str(row.get("change", "unknown")) for row in rows)
    kernel_set_counts = Counter(
        str(row.get("kernel_set_status", "unknown"))
        for row in rows
        if row.get("kind") == "cubin"
    )
    size_delta = 0
    for row in rows:
        delta = row.get("size_delta", 0)
        if isinstance(delta, int):
            size_delta += delta
    parts = [
        f"rows={len(rows)}", f"touched_cubins={len(touched_cubins)}",
        f"whole_cubins={len(report.get('changed_cubins', []))}",
        f"kernels={len(report.get('changed_kernels', []))}", f"size_delta={size_delta}",
        f"changes={_count_text(change_counts)}",
    ]
    if kernel_set_counts:
        parts.append(f"kernel_sets={_count_text(kernel_set_counts)}")
    return "change summary: " + "; ".join(parts)


def _print_change_report_summary(report: dict[str, object]) -> None:
    _session.emit(_change_report_summary_text(report))


def _change_row_details(row: dict[str, object]) -> str:
    details: list[str] = []
    if row["kind"] == "cubin":
        active = row.get("active_kernels")
        if isinstance(active, list):
            details.append("active=" + (",".join(str(item) for item in active) or "-"))
        details.append(
            "kernels="
            + _project._kernel_list_text(row.get("manifest_kernels"))
            + "->"
            + _project._kernel_list_text(row.get("replacement_kernels"))
        )
        details.append(f"kernel_set={row.get('kernel_set_status', 'unknown')}")
    else:
        map_summary = row.get("map")
        if isinstance(map_summary, dict):
            headers = map_summary.get("headers")
            if isinstance(headers, dict) and headers:
                details.append("headers=" + ",".join(f"{key}={value}" for key, value in sorted(headers.items())))
            details.append(f"new={map_summary.get('new_count', 0)}")
            details.append(f"moved={map_summary.get('moved_count', 0)}")
    return ";".join(details) or "-"


def _print_change_rows_table(report: dict[str, object], *, heading: str | None = None) -> None:
    if heading is not None:
        _session.emit(heading)
    _session.emit("kind\tid\tchange\tsize_delta\tcurrent_size\tcurrent_sha256\tdetails")
    for row in report["rows"]:
        _session.emit(
            f"{row['kind']}\t{row['id']}\t{row['change']}\t{row['size_delta']}\t"
            f"{row['current_size']}\t{str(row['current_sha256'])[:16]}\t{_change_row_details(row)}"
        )


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import cubins as _cubins  # noqa: E402
from kerneltools.sassedit import jtcopy as _jtcopy  # noqa: E402
from kerneltools.sassedit import jumptables as _jumptables  # noqa: E402
