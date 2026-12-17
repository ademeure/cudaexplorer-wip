"""The project bundle: dump manifests, `cuda-edit dump` and its replay,
whole-cubin replacements, cuobjdump listings and the `dump` verb."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from kerneltools.sassedit import session as _session
from rsi_core import names as _names
from rsi_core import serve_mode

_S = _session.current


def _workspace_sass_name(stem: str) -> str:
    return f"{stem}{_common.WORKSPACE_SASS_JSONL_EXT}"


def _workspace_human_sass_name(stem: str) -> str:
    return f"{stem}{_common.WORKSPACE_HUMAN_SASS_EXT}"


def _workspace_source_candidates(cdir: Path) -> list[Path]:
    paths = set(cdir.glob(f"*{_common.WORKSPACE_SASS_JSONL_EXT}"))
    paths.update(cdir.glob("*.sass"))
    return sorted(paths)


def _safe_manifest_component(value: object, path: Path, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: manifest {field} must be a non-empty string")
    posix = PurePosixPath(value)
    if posix.is_absolute() or len(posix.parts) != 1 or posix.name in {".", ".."} or "/" in value:
        raise ValueError(f"{path}: manifest {field} must be a single relative path component, got {value!r}")
    if "\\" in value:
        raise ValueError(f"{path}: manifest {field} must be a single relative path component, got {value!r}")
    return value


def _safe_cli_component(value: str, option: str) -> str:
    if not value:
        raise ValueError(f"{option} needs a non-empty cubin directory")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or len(parsed.parts) != 1:
        raise ValueError(f"{option} cubin directory must be a single relative path component, got {value!r}")
    if value in {".", ".."}:
        raise ValueError(f"{option} cubin directory must be a single relative path component, got {value!r}")
    return value


def _safe_manifest_kernel_name(value: object, path: Path) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: manifest kernel name must be a non-empty string")
    return value


def _safe_manifest_orig_len(value: object, path: Path, kernel_name: str) -> int:
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{path}: manifest kernel {kernel_name!r} orig_len must be a positive integer")
    if value % 16:
        raise ValueError(f"{path}: manifest kernel {kernel_name!r} orig_len 0x{value:x} is not 16-byte aligned")
    return value


def _manifest_fs_check(dump_dir: Path, manifest: dict, manifest_path: Path) -> None:
    """The filesystem half of manifest validation, stamped or not: deleted payloads and unlisted cubin
    dirs are state, not bytes."""
    if not dump_dir.is_dir():
        raise ValueError(f"{dump_dir}: bundle directory is missing")
    seen_dirs: set[str] = set()
    for cubin in manifest.get("cubins", []):
        cubin_dir = str(cubin.get("dir", ""))
        seen_dirs.add(cubin_dir)
        cdir = dump_dir / cubin_dir
        if not cdir.is_dir():
            raise ValueError(f"{cdir}: manifest cubin directory is missing")
        if not (cdir / "cubin.cubin").is_file():
            raise ValueError(f"{cdir / 'cubin.cubin'}: manifest cubin payload is missing")
    for extra_dir in sorted(dump_dir.glob("cubin*")):
        if extra_dir.is_dir() and extra_dir.name not in seen_dirs:
            expected = ", ".join(sorted(seen_dirs)) or "(none)"
            raise ValueError(
                f"{extra_dir}: cubin directory does not appear in manifest; expected one of: {expected}"
            )


def _load_dump_manifest(dump_dir: Path) -> dict:
    manifest_path = dump_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"{dump_dir}: missing manifest.json; run `python -m kernelbox.sass_workflow dump` first")
    ck, data = _files._cached_file(manifest_path)
    # the structural half is pure on the bytes, so validated content skips it; every call still parses
    # its own dict
    if _files._derived_get(("manifest_ok", ck[2], os.path.realpath(dump_dir))) is not None:
        manifest = json.loads(data)
        _manifest_fs_check(dump_dir, manifest, manifest_path)
        return manifest
    manifest = json.loads(data)
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path}: manifest root must be an object")
    cubins = manifest.get("cubins")
    if not isinstance(cubins, list):
        raise ValueError(f"{manifest_path}: manifest cubins must be a list")

    seen_dirs: set[str] = set()
    seen_idxs: set[int] = set()
    for cubin_no, cubin in enumerate(cubins):
        if not isinstance(cubin, dict):
            raise ValueError(f"{manifest_path}: manifest cubins[{cubin_no}] must be an object")
        cubin_dir = _safe_manifest_component(cubin.get("dir"), manifest_path, f"cubins[{cubin_no}].dir")
        if cubin_dir in seen_dirs:
            raise ValueError(f"{manifest_path}: duplicate cubin dir {cubin_dir!r}")
        seen_dirs.add(cubin_dir)
        idx = cubin.get("idx")
        if not isinstance(idx, int) or idx < 0:
            raise ValueError(f"{manifest_path}: manifest cubins[{cubin_no}].idx must be a non-negative integer")
        if idx in seen_idxs:
            raise ValueError(f"{manifest_path}: duplicate cubin idx {idx}")
        seen_idxs.add(idx)
        cdir = dump_dir / cubin_dir
        if not cdir.is_dir():
            raise ValueError(f"{cdir}: manifest cubin directory is missing")
        cubin_path = cdir / "cubin.cubin"
        if not cubin_path.is_file():
            raise ValueError(f"{cubin_path}: manifest cubin payload is missing")
        kernels = cubin.get("kernels")
        if not isinstance(kernels, list):
            raise ValueError(f"{manifest_path}: manifest cubins[{cubin_no}].kernels must be a list")
        seen_kernel_names: set[str] = set()
        seen_kernel_bins: set[str] = set()
        for kernel_no, kernel in enumerate(kernels):
            if not isinstance(kernel, dict):
                raise ValueError(
                    f"{manifest_path}: manifest cubins[{cubin_no}].kernels[{kernel_no}] must be an object"
                )
            kernel_name = _safe_manifest_kernel_name(kernel.get("name"), manifest_path)
            if kernel_name in seen_kernel_names:
                raise ValueError(f"{manifest_path}: duplicate kernel name {kernel_name!r} in cubin {cubin_dir}")
            seen_kernel_names.add(kernel_name)
            bin_name = _safe_manifest_component(
                kernel.get("bin"), manifest_path, f"cubins[{cubin_no}].kernels[{kernel_no}].bin",
            )
            if not bin_name.endswith(".bin"):
                raise ValueError(f"{manifest_path}: manifest kernel {kernel_name!r} bin must end in .bin")
            if bin_name in seen_kernel_bins:
                raise ValueError(f"{manifest_path}: duplicate kernel bin {bin_name!r} in cubin {cubin_dir}")
            seen_kernel_bins.add(bin_name)
            _safe_manifest_orig_len(kernel.get("orig_len"), manifest_path, kernel_name)

    for extra_dir in sorted(dump_dir.glob("cubin*")):
        if extra_dir.is_dir() and extra_dir.name not in seen_dirs:
            expected = ", ".join(sorted(seen_dirs)) or "(none)"
            raise ValueError(
                f"{extra_dir}: cubin directory does not appear in manifest; expected one of: {expected}"
            )
    # the walk also proved this dir's layout: skip it only for the same dir
    _files._derived_put(("manifest_ok", ck[2], os.path.realpath(dump_dir)), True)
    return manifest


def _file_fingerprint(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {"path": str(path), "size": len(data), "sha256": _tools._sha256_bytes(data)}


def _dump_artifact_relpaths(dump_dir: Path) -> list[str]:
    if not dump_dir.exists():
        return []
    names = (
        "manifest.json", _common.WORKFLOW_LOCK_NAME, _common.WORKSPACE_MANIFEST_NAME,
        _common.WORKSPACE_IR_NAME, _common.PROJECT_STATUS_NAME, _common.PROJECT_PLAN_NAME,
        _common.PROJECT_GUIDE_NAME,
    )
    rels: list[str] = []
    for name in names:
        if (dump_dir / name).exists():
            rels.append(name)
    for path in sorted(dump_dir.iterdir()):
        if re.fullmatch(r"cubin\d+", path.name):
            rels.append(path.name + ("/" if path.is_dir() else ""))
    return rels


def _preflight_dump_destination(args: argparse.Namespace) -> None:
    dump_dir = Path(args.dir)
    if dump_dir.exists() and not dump_dir.is_dir():
        raise ValueError(f"{dump_dir}: destination exists and is not a directory")
    if getattr(args, "overwrite", False):
        return
    artifacts = _dump_artifact_relpaths(dump_dir)
    if artifacts:
        shown = ", ".join(artifacts[:8])
        if len(artifacts) > 8:
            shown += ", ..."
        raise ValueError(
            f"{dump_dir}: destination contains existing dump artifact(s): {shown}; "
            "pass --overwrite to replace the bundle"
        )
    if dump_dir.exists():
        entries = sorted(path.name + ("/" if path.is_dir() else "") for path in dump_dir.iterdir())
        if entries:
            shown = ", ".join(entries[:8])
            if len(entries) > 8:
                shown += ", ..."
            raise ValueError(
                f"{dump_dir}: destination is not empty: {shown}; "
                "pass --overwrite to replace it"
            )


def _publish_atomic_dump(build_dir: Path, final_dir: Path) -> None:
    if final_dir.exists() and not final_dir.is_dir():
        raise ValueError(f"{final_dir}: destination exists and is not a directory")
    final_parent = final_dir.parent
    backup_dir = build_dir.parent / "previous"
    if backup_dir.exists():
        raise ValueError(f"{backup_dir}: internal temporary backup already exists")

    if final_dir.exists():
        final_dir.rename(backup_dir)
        try:
            build_dir.rename(final_dir)
        except OSError:
            if not final_dir.exists():
                backup_dir.rename(final_dir)
            raise
        shutil.rmtree(backup_dir)
    else:
        final_parent.mkdir(parents=True, exist_ok=True)
        build_dir.rename(final_dir)


def _bundle_fingerprint_file_entry(dump_dir: Path, rel: PurePosixPath) -> dict[str, object]:
    path = dump_dir.joinpath(*rel.parts)
    entry: dict[str, object] = {"path": rel.as_posix()}
    if not path.exists():
        return {**entry, "state": "missing"}
    if not path.is_file():
        return {**entry, "state": "not-file"}
    data = path.read_bytes()
    return {**entry, "state": "file", "size": len(data), "sha256": _tools._sha256_bytes(data)}


def _project_bundle_fingerprint(dump_dir: Path) -> dict[str, object]:
    manifest = _load_dump_manifest(dump_dir)
    rels: set[PurePosixPath] = {
        PurePosixPath("manifest.json"),
        PurePosixPath(_common.WORKFLOW_LOCK_NAME),
    }

    workspace_path = dump_dir / _common.WORKSPACE_MANIFEST_NAME
    if workspace_path.exists():
        rels.add(PurePosixPath(_common.WORKSPACE_MANIFEST_NAME))

    for cubin in manifest.get("cubins", []):
        cubin_dir = PurePosixPath(str(cubin["dir"]))
        cdir = dump_dir.joinpath(*cubin_dir.parts)
        rels.add(cubin_dir / "cubin.cubin")
        for kernel in cubin.get("kernels", []):
            bin_rel = cubin_dir / str(kernel["bin"])
            rels.add(bin_rel)
            map_rel = bin_rel.with_suffix(".map")
            if dump_dir.joinpath(*map_rel.parts).exists():
                rels.add(map_rel)
        for map_path in sorted(cdir.glob("*.map")):
            rels.add(cubin_dir / map_path.name)

    if workspace_path.exists():
        workspace = _workspace._load_workspace_manifest(dump_dir)
        rows = workspace.get("kernels", [])
        assert isinstance(rows, list)
        for idx, row in enumerate(rows):
            assert isinstance(row, dict)
            for key in ("bin", "sass", "human_sass"):
                value = row.get(key)
                if key == "human_sass" and not value:
                    continue
                rels.add(_workspace._safe_workspace_relpath(value, workspace_path, f"kernels[{idx}].{key}"))

    entries = [_bundle_fingerprint_file_entry(dump_dir, rel) for rel in sorted(rels, key=lambda item: item.as_posix())]
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {
        "format": "qrc-bundle-fingerprint-v1", "sha256": _tools._sha256_bytes(payload),
        "file_count": len(entries),
    }


def _project_report_file_status(dump_dir: Path, current_fingerprint: dict[str, object]) -> dict[str, object]:
    current_sha = str(current_fingerprint.get("sha256", ""))
    rows: list[dict[str, object]] = []
    for name in (_common.PROJECT_STATUS_NAME, _common.PROJECT_PLAN_NAME):
        path = dump_dir / name
        row: dict[str, object] = {"path": name, "exists": path.exists(), "fresh": False}
        if not path.exists():
            row["status"] = "missing"
            rows.append(row)
            continue
        try:
            report = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            row["status"] = "unreadable"
            row["error"] = str(exc)
            rows.append(row)
            continue
        if not isinstance(report, dict):
            row["status"] = "malformed"
            rows.append(row)
            continue
        fingerprint = report.get("bundle_fingerprint")
        row["report_format"] = report.get("format")
        row["created_utc"] = report.get("created_utc")
        if not isinstance(fingerprint, dict) or fingerprint.get("format") != "qrc-bundle-fingerprint-v1":
            row["status"] = "missing-fingerprint"
            rows.append(row)
            continue
        report_sha = fingerprint.get("sha256")
        row["report_bundle_sha256"] = report_sha
        row["current_bundle_sha256"] = current_sha
        row["fresh"] = report_sha == current_sha
        row["status"] = "fresh" if row["fresh"] else "stale"
        rows.append(row)

    stale = [str(row["path"]) for row in rows if row.get("exists") and not row.get("fresh")]
    missing = [str(row["path"]) for row in rows if not row.get("exists")]
    return {
        "format": "qrc-project-report-files-v1", "bundle_fingerprint": current_fingerprint,
        "all_fresh": not stale and not missing, "stale": stale, "missing": missing, "files": rows,
    }


def _normalize_sha256_guard(value: str, option: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError(f"{option} must be exactly 64 hexadecimal characters, got {value!r}")
    return value.lower()


def cmd_dump(args: argparse.Namespace) -> int:
    """Dump a cubin, fatbin or host binary into an editable project bundle; a rejected destination fails
    before any write."""
    timer = _common._timer_from_args(args)
    final_dir = Path(args.dir)
    try:
        with timer.phase("destination-preflight"):
            _preflight_dump_destination(args)
    except (OSError, ValueError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)

    messages: list[str] = []
    cuda_output = ""
    build_dir: Path | None = None
    try:
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{final_dir.name}.build-", dir=final_dir.parent) as tmp:
            build_dir = Path(tmp) / "bundle"
            with timer.phase("cuda-edit.dump"):
                dump_code, dump_output = _cuda_edit_dump_raw(Path(args.input), build_dir)
            cuda_output = dump_output.replace(str(build_dir), str(final_dir))
            if dump_code:
                if cuda_output:
                    _session.emit(cuda_output, end="" if cuda_output.endswith("\n") else "\n")
                return dump_code
            with timer.phase("workflow-lock"):
                _provenance._write_workflow_lock(args.input, build_dir, recorded_dump_dir=final_dir)
            with timer.phase("manifest-check"):
                _verify_manifest_expectations(build_dir, args, emit=False)
            if args.expect_cubins is not None:
                messages.append(f"verified manifest cubin count {args.expect_cubins}")
            if args.expect_kernels is not None:
                messages.append(f"verified manifest kernel count {args.expect_kernels}")
            if args.expect_kernel_names is not None:
                messages.append(f"verified manifest kernel names {args.expect_kernel_names}")
            if args.decompile_sass:
                with timer.phase("decompile-sass"):
                    workspace = _workspace._decompile_all_dump(
                        build_dir, labels=not args.decompile_no_labels,
                        no_indirect_targets=args.decompile_no_indirect_targets, overwrite=True,
                        allow_undecoded=args.allow_undecoded, recorded_dump_dir=final_dir,
                    )
                messages.append(
                    f"decompiled {workspace['kernel_count']} kernel(s) to "
                    f"{_common.WORKSPACE_MANIFEST_NAME}"
                )
            with timer.phase("project-reports"):
                written = _status._write_project_bundle_reports(build_dir, recorded_dump_dir=final_dir)
            messages.append(f"wrote project reports: {', '.join(written)}")
            messages.append(f"wrote project guide: {_common.PROJECT_GUIDE_NAME}")
            with timer.phase("publish-dump"):
                _publish_atomic_dump(build_dir, final_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        message = str(exc)
        if build_dir is not None:
            message = message.replace(str(build_dir), str(final_dir))
        return _session.refuse(f"error: {message}", rc=1, file=sys.stderr)

    if cuda_output:
        _session.emit(cuda_output, end="" if cuda_output.endswith("\n") else "\n")
    for message in messages:
        _session.emit(message)
    _common._print_timings(args, timer)
    return 0


def cmd_session_info(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    try:
        lock = _provenance._load_workflow_lock(dump_dir)
        current, mismatches = _provenance._compare_workflow_lock(lock, full_current=True)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    report = {
        "dump_dir": str(dump_dir), "lock_path": str(dump_dir / _common.WORKFLOW_LOCK_NAME),
        "matches_current": not mismatches, "mismatches": mismatches, "recorded": lock,
        "current": current,
    }
    if args.json:
        _common.emit_json(report, indent=2, sort_keys=True)
    else:
        _session.emit(f"workflow lock: {report['lock_path']}")
        _session.emit(f"matches current tools: {'yes' if not mismatches else 'no'}")
        _session.emit(f"recorded input: {lock.get('input', '(unknown)')}")
        deps = lock.get("dependencies", {})
        if isinstance(deps, dict):
            nv = deps.get("sass_isa", {})
            ce = deps.get("cuda_edit", {})
            if isinstance(nv, dict):
                _session.emit(f"recorded sass_isa.schema_sha256: {nv.get('schema_sha256', '(unknown)')}")
            if isinstance(ce, dict):
                _session.emit(f"recorded cuda_edit.sha256: {ce.get('sha256', '(unknown)')}")
        for mismatch in mismatches:
            _session.emit(
                f"mismatch {mismatch['field']}: "
                f"recorded={mismatch['recorded']!r} current={mismatch['current']!r}"
            )
    return 0 if not mismatches or args.warn_only else 1


def _verify_workflow_session_match(dump_dir: Path) -> None:
    lock = _provenance._load_workflow_lock(dump_dir)
    _current, mismatches = _provenance._compare_workflow_lock(lock)
    if mismatches:
        details = "; ".join(
            f"{item['field']} recorded={item['recorded']!r} current={item['current']!r}"
            for item in mismatches
        )
        raise ValueError(f"{dump_dir}: workflow lock does not match current tools: {details}")


def _run_session_preflight(args: argparse.Namespace, dump_dir: Path) -> None:
    if getattr(args, "require_session_match", False):
        _verify_workflow_session_match(dump_dir)


def _workflow_lock_status_report(dump_dir: Path) -> dict[str, object]:
    try:
        lock = _provenance._load_workflow_lock(dump_dir)
        _current, mismatches = _provenance._compare_workflow_lock(lock)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        status = "missing" if not (dump_dir / _common.WORKFLOW_LOCK_NAME).exists() else "malformed"
        return {"status": status, "error": str(exc), "mismatch_count": 0, "mismatches": []}
    if not mismatches:
        return {"status": "matches-current", "mismatch_count": 0, "mismatches": []}
    return {"status": "mismatch", "mismatch_count": len(mismatches), "mismatches": mismatches}


def _parse_csv_list(value: str, option: str, noun: str, *, unique: bool = True) -> list[str]:
    """The one comma-separated CLI list parser ('-' -> empty)."""
    if value == "-":
        return []
    items = [item.strip() for item in value.split(",")]
    if not items or any(not item for item in items):
        raise ValueError(f"{option} must be a comma-separated list of non-empty {noun}, or '-'")
    if unique and len(set(items)) != len(items):
        raise ValueError(f"{option} contains duplicate {noun}: {value!r}")
    return items


def _parse_expected_name_list(value: str, option: str) -> list[str]:
    # duplicate names pass through here
    return _parse_csv_list(value, option, "names", unique=False)


def _verify_manifest_expectations(dump_dir: Path, args: argparse.Namespace, *, emit: bool = True) -> None:
    manifest = _load_dump_manifest(dump_dir)
    cubins = manifest.get("cubins", [])
    kernel_names = [kernel["name"] for cubin in cubins for kernel in cubin.get("kernels", [])]
    expect_cubins = getattr(args, "expect_cubins", None)
    if expect_cubins is not None:
        if expect_cubins < 0:
            raise ValueError("--expect-cubins must be non-negative")
        if len(cubins) != expect_cubins:
            raise ValueError(f"{dump_dir}: expected {expect_cubins} cubin(s), got {len(cubins)}")
        if emit:
            _session.emit(f"verified manifest cubin count {expect_cubins}")
    expect_kernels = getattr(args, "expect_kernels", None)
    if expect_kernels is not None:
        if expect_kernels < 0:
            raise ValueError("--expect-kernels must be non-negative")
        if len(kernel_names) != expect_kernels:
            raise ValueError(f"{dump_dir}: expected {expect_kernels} kernel(s), got {len(kernel_names)}")
        if emit:
            _session.emit(f"verified manifest kernel count {expect_kernels}")
    expect_kernel_names = getattr(args, "expect_kernel_names", None)
    if expect_kernel_names is not None:
        expected = _parse_expected_name_list(expect_kernel_names, "--expect-kernel-names")
        if sorted(kernel_names) != sorted(expected):
            expected_text = ",".join(expected) or "-"
            got_text = ",".join(kernel_names) or "-"
            raise ValueError(f"{dump_dir}: expected kernel names {expected_text}, got {got_text}")
        if emit:
            _session.emit(f"verified manifest kernel names {','.join(expected) or '-'}")


def _read_map_identity(path: Path) -> dict[str, str]:
    identity: dict[str, str] = {}
    has_version = False
    for raw in path.read_text().splitlines():
        stripped = raw.strip()
        if stripped == "# qrc-map v1":
            has_version = True
            continue
        m = re.match(r"^#\s+qrc-map-source-([A-Za-z0-9_-]+)\s+(.*?)\s*$", stripped)
        if m:
            identity[f"source_{m.group(1).replace('-', '_')}"] = m.group(2)
    if not has_version:
        raise ValueError(
            f"{path}: missing qrc map identity; regenerate the map with "
            "`python -m kernelbox.sass_workflow assemble-text --map`"
        )
    for key in _common.SOURCE_META_KEYS:
        if key not in identity:
            raise ValueError(f"{path}: missing qrc map identity field {key.replace('_', '-')}")
    return identity


# the replay trees live on the Session
_DUMP_REPLAY_MAX = 16
# $TMPDIR/kbox-dump-replay-<uid>/
_DUMP_REPLAY_PURPOSE = "kbox-dump-replay"
_DUMP_REPLAY_PREFIX = "kbox_dump_replay_"


def legacy_dump_replay_roots():
    """Existing unowned replay trees, without creating or reclaiming any directory."""
    from rsi_core import pidreclaim, private_tmp
    parent = private_tmp.lasting_tempdir()
    with os.scandir(parent) as entries:
        flat = [entry.path for entry in entries if entry.name.startswith(_DUMP_REPLAY_PREFIX)]
    return [pidreclaim.parent_path(_DUMP_REPLAY_PURPOSE, parent), *flat]


def _remove_if_owner(path: str, owner: int) -> None:
    if os.getpid() == owner:
        shutil.rmtree(path, ignore_errors=True)


class _ReplayRoot:
    """One process's replay root, removed by the process that made it; a fork child never removes it, so
    a child cannot take the live parent's root."""

    def __init__(self, name: str) -> None:
        import weakref
        self.name = name
        self.owner_pid = os.getpid()
        self._finalizer = weakref.finalize(self, _remove_if_owner, name, self.owner_pid)


def _new_dump_replay_root() -> _ReplayRoot:
    """This process's replay root. A SIGKILLed worker runs no finalizer (1,938 roots, 44,680 inodes on
    the build box's /tmp), so roots are named `<pid>-<start>-*` and the first maker reclaims those of
    dead processes (rsi_core.pidreclaim). A fork child makes its own on first use. It serves every
    kernel the process edits, so it sits in the process's lasting temp dir, never in one op's."""
    from rsi_core import pidreclaim, private_tmp
    private = serve_mode.session_memo_dir("dump-replay") if serve_mode.owned_memos() else None
    if private is not None:
        os.makedirs(private, mode=0o700, exist_ok=True)
    return _ReplayRoot(pidreclaim.make(_DUMP_REPLAY_PURPOSE, flat_prefix=_DUMP_REPLAY_PREFIX,
                                       base=private if private is not None else private_tmp.lasting_tempdir()))


def _live_replay_root(s) -> str:
    """The Session's replay root, remade with its slots dropped when a reclaimer took it."""
    root = s.dump_replay_root
    if root is not None and not os.path.isdir(root.name):
        s.dump_replay_slots.clear()
        s.dump_replay_lost.append(root)  # see Session.dump_replay_lost
        root = None
    if root is None:
        root = s.dump_replay_root = _new_dump_replay_root()
    return root.name


def _new_slot(s):
    """A fresh slot dir, or None when the root vanished twice (the dump is then not cached)."""
    for _ in range(2):
        with s.dump_replay_lock:
            try:
                return tempfile.mkdtemp(prefix="slot-", dir=_live_replay_root(s))
            except FileNotFoundError:
                continue  # the root went between the check and the mkdir
    return None


def _rewrite_dump_input_path(out_dir: Path, input_path: Path) -> None:
    # a replayed tree differs from a fresh one only in the recorded input path, which the fnv/len
    # validators re-read: it must name this call's input
    manifest_path = out_dir / "manifest.json"
    raw = manifest_path.read_text()
    # Match cuda-edit's canonical path and UTF-8 string spelling. Replacing
    # json.dumps(old) would silently miss a literal non-ASCII filename.
    field = re.search(r'"input"\s*:\s*\{\s*"path"\s*:\s*', raw)
    if field is None:
        raise ValueError(f"{manifest_path}: cannot locate the input path for replay")
    old, end = json.JSONDecoder().raw_decode(raw, field.end())
    if old == str(input_path):
        return  # same recorded path: the tree is byte-exact
    # Replace only this field, preserving cuda-edit's formatting elsewhere.
    path = json.dumps(str(input_path), ensure_ascii=False)
    manifest_path.write_text(raw[:field.end()] + path + raw[end:])
    txt = out_dir / "manifest.txt"
    if txt.is_file():
        lines = txt.read_text().splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.startswith("@input\t"):
                lines[i] = f"@input\t{input_path}\n"
                break
        txt.write_text("".join(lines))


def _dump_stdout_template(stdout: str, input_path: Path, out_dir: Path):
    """The replayable form of a `cuda-edit dump` summary -> (counts text, later lines), or None. Only the
    first line names the two paths; any other shape runs the dump again."""
    head, sep, rest = stdout.partition("\n")
    pre, post = f"dumped {input_path} (", f") -> {out_dir}"
    if (len(head) <= len(pre) + len(post) or not head.startswith(pre)
            or not head.endswith(post)
            or str(input_path) in rest or str(out_dir) in rest):
        return None
    return head[len(pre):len(head) - len(post)], sep + rest


def _cuda_edit_dump_raw(input_path: Path, out_dir: Path, *, expected=None) -> tuple[int, str]:
    """`cuda-edit dump` with per-session replay -> (returncode, output). The key is the cubin bytes plus
    the cuda-edit identity; a textedit apply dumps one cubin 4x (~0.4 s each). A replay prints what the
    fresh dump printed, with this call's paths (SE0-3)."""
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    # cuda-edit reopens the name. A build can replace it after either the
    # caller's read or ours. Never store the new dump under the old key.
    with input_path.open("rb") as src:
        before = _files._file_sig(os.fstat(src.fileno()))
        data = src.read()
    if expected is not None and data != expected:
        return 1, f"{input_path} changed before the dump. Please retry with the current build.\n"
    ce = Path(_tools.locate_cuda_edit())
    st = ce.stat()
    key = (_tools._sha256_bytes(data), len(data), str(ce.resolve()), st.st_mtime_ns, st.st_size)
    s = _S()
    # a request that keeps nothing (rsi_core.serve_mode) neither replays a slot nor publishes one: a
    # slot is a copy of a user's cubin dump, and a hit would say someone dumped these bytes before
    keep = not serve_mode.keep_nothing()
    # the copy runs under the lock, so eviction never removes a tree mid-restore; a slot whose tree
    # vanished is a miss, any other copy error fails the call
    with s.dump_replay_lock:
        slot = s.dump_replay_slots.get(key) if keep else None
        if slot is not None:
            tree, (counts, rest) = slot
            try:
                shutil.copytree(tree, out_dir, dirs_exist_ok=True)
            except (OSError, shutil.Error):
                if os.path.isdir(tree):
                    raise
                del s.dump_replay_slots[key]
                slot = None
    if slot is not None:
        canonical = input_path.resolve()
        if _files._file_sig(canonical.stat()) != before:
            return 1, f"{input_path} changed during the dump. Please retry with the current build.\n"
        _rewrite_dump_input_path(out_dir, canonical)
        return 0, f"dumped {input_path} ({counts}) -> {out_dir}{rest}"
    try:
        proc = subprocess.run(
            # sources come from the native decoder, and apply has its own oracle gate: no disasm.txt
            [str(ce), "dump", str(input_path), str(out_dir), "--no-disasm"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=_common.CUDA_EDIT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return 124, (f"cuda-edit dump of {input_path} ran longer than "
                     f"{_common.CUDA_EDIT_TIMEOUT_S} s; refusing the dump\n")
    if proc.returncode:
        return proc.returncode, proc.stdout or ""
    try:
        current = _files._file_sig(input_path.stat())
    except OSError:
        current = None
    if current != before:
        return 1, f"{input_path} changed during the dump. Please retry with the current build.\n"
    template = _dump_stdout_template(proc.stdout or "", input_path, out_dir)
    if template is None or not keep:
        return 0, proc.stdout or ""
    fresh = _new_slot(s)
    if fresh is None:
        return 0, proc.stdout or ""
    # copy outside the lock into a private slot; publish only a whole tree, evicting at publish time
    keep = os.path.join(fresh, "tree")
    try:
        os.mkdir(keep)  # never makes a vanished slot again
        shutil.copytree(out_dir, keep, dirs_exist_ok=True)
    except (OSError, shutil.Error):
        if os.path.isdir(fresh):
            raise
        return 0, proc.stdout or ""  # the slot vanished mid-copy: not cached
    drop = []
    with s.dump_replay_lock:
        if key in s.dump_replay_slots:
            drop.append(fresh)  # another thread published it
        else:
            while len(s.dump_replay_slots) >= _DUMP_REPLAY_MAX:
                _, (victim, _template) = s.dump_replay_slots.popitem()
                drop.append(os.path.dirname(victim))
            s.dump_replay_slots[key] = (keep, template)
    for d in drop:  # out of the slots already: no reader can reach it
        shutil.rmtree(d, ignore_errors=True)
    return 0, proc.stdout or ""


def _cuda_edit_dump(input_path: Path, out_dir: Path, error_prefix: str, *, expected=None) -> None:
    code, output = _cuda_edit_dump_raw(input_path, out_dir, expected=expected)
    if code:
        raise ValueError(f"{error_prefix}: {output.strip()}")


def _dump_original_cubin_kernels_subproc(cubin_path: Path, data: bytes) -> dict[str, bytes]:
    with tempfile.TemporaryDirectory(prefix="qrc_orig_cubin_") as tmp:
        tmpdir = Path(tmp)
        _cuda_edit_dump(cubin_path, tmpdir, f"could not inspect original {cubin_path}", expected=data)
        manifest = json.loads((tmpdir / "manifest.json").read_text())
        out: dict[str, bytes] = {}
        for cubin in manifest.get("cubins", []):
            cdir = tmpdir / cubin["dir"]
            for kernel in cubin.get("kernels", []):
                out[kernel["name"]] = (cdir / kernel["bin"]).read_bytes()
        return out


def _dump_original_cubin_kernels(cubin_path: Path) -> dict[str, bytes]:
    key, data = _files._cached_file(cubin_path)
    cached = _S().raw_cubin_kernels.get(key)
    if cached is not None:
        return dict(cached)
    from rsi_core import cudaparsers_native as _cn
    from kerneltools.sassedit import cubin as _cubin

    def native():
        got = _cn.dump_cubin_mem(data)
        if got is _cn.OUTSIDE or got is _cn.REFUSED:
            return got
        return {k["name"]: k["text"] for k in got["kernels"]}

    if _cn.mode() != "shadow-strict" and _cubin._cuda_edit_overridden():
        out = _dump_original_cubin_kernels_subproc(cubin_path, data)
    else:
        out = _cn.choose(
            "dump_original_cubin_kernels",
            native,
            lambda: _dump_original_cubin_kernels_subproc(cubin_path, data),
        )
    _session.memo_put(_S().raw_cubin_kernels, key, dict(out))
    return out


def _fnv1a_hex(data: bytes) -> str:
    """FNV-1a 64 of ``data`` as 16 hex digits (``rsi_core.names.fnv1a64``, the hash of cuda-edit's
    dump manifest and of the C worker), memoized by content on the session: an apply hashes the same
    input cubin again and again."""
    key = ("fnv1a", _tools._sha256_bytes(data))
    got = _files._derived_get(key)
    if got is None:
        got = f"{_names.fnv1a64(data):016x}"
        _files._derived_put(key, got)
    return got


def _manifest_input_path_and_bytes(dump_dir: Path, manifest: dict, *, force: bool) -> tuple[Path, bytes]:
    manifest_path = dump_dir / "manifest.json"
    input_info = manifest.get("input")
    if not isinstance(input_info, dict):
        raise ValueError(f"{manifest_path}: missing input manifest object; re-dump with current cuda-edit")
    path_value = input_info.get("path")
    if not isinstance(path_value, str) or not path_value:
        raise ValueError(f"{manifest_path}: missing input.path; re-dump with current cuda-edit")
    input_path = Path(path_value)
    if not input_path.is_file():
        raise ValueError(f"{manifest_path}: input path {path_value!r} is missing; re-dump before validating")
    content_key, data = _files._cached_file(input_path)
    expected_len = input_info.get("len")
    expected_fnv = input_info.get("fnv1a")
    if not isinstance(expected_len, int) or expected_len < 0:
        raise ValueError(f"{manifest_path}: input.len must be a non-negative integer")
    if not isinstance(expected_fnv, str) or not re.fullmatch(r"[0-9a-fA-F]{16}", expected_fnv):
        raise ValueError(f"{manifest_path}: input.fnv1a must be a 16-digit hex string")
    fnv_key = ("fnv1a", content_key[2])
    got_fnv = _files._derived_get(fnv_key)
    if got_fnv is None:
        got_fnv = _fnv1a_hex(data)
        _files._derived_put(fnv_key, got_fnv)
    if not force and (len(data) != expected_len or got_fnv != expected_fnv.lower()):
        raise ValueError(
            f"{manifest_path}: input {input_path} changed since dump (length/fingerprint mismatch); "
            "re-dump before validating or use apply --force intentionally"
        )
    return input_path, data


def _validate_manifest_input_current(dump_dir: Path) -> None:
    manifest = _load_dump_manifest(dump_dir)
    _manifest_input_path_and_bytes(dump_dir, manifest, force=False)


def _dump_manifest_input_cubins(
    dump_dir: Path, manifest: dict, *, force: bool,
) -> dict[str, dict[str, object]]:
    input_path, input_data = _manifest_input_path_and_bytes(dump_dir, manifest, force=force)
    cache_key = (
        str(dump_dir.resolve()), _tools._file_stat_cache_key(dump_dir / "manifest.json"),
        str(input_path.resolve()), len(input_data), _fnv1a_hex(input_data),
    )
    cached = _S().dump_input_cubins.get(cache_key)
    if cached is not None:
        return cached
    with tempfile.TemporaryDirectory(prefix="qrc_manifest_input_") as tmp:
        tmpdir = Path(tmp)
        _cuda_edit_dump(input_path, tmpdir, f"could not inspect manifest input {input_path}", expected=input_data)
        original_manifest = _load_dump_manifest(tmpdir)
        original_by_idx: dict[int, dict] = {}
        for cubin in original_manifest.get("cubins", []):
            original_by_idx[cubin["idx"]] = cubin

        out: dict[str, dict[str, object]] = {}
        for cubin in manifest.get("cubins", []):
            original = original_by_idx.get(cubin["idx"])
            if original is None:
                raise ValueError(
                    f"{dump_dir / 'manifest.json'}: input no longer has cubin idx {cubin['idx']}; "
                    "re-dump before applying"
                )
            original_dir = tmpdir / original["dir"]
            kernels: dict[str, bytes] = {}
            for kernel in original.get("kernels", []):
                kernels[kernel["name"]] = (original_dir / kernel["bin"]).read_bytes()
            out[cubin["dir"]] = {
                "payload": (original_dir / "cubin.cubin").read_bytes(), "kernels": kernels,
                "sm": original.get("sm"),
            }
        _session.memo_put(_S().dump_input_cubins, cache_key, out)
        return out


def _validate_whole_cubin_replacements(dump_dir: Path, *, force: bool = False) -> None:
    manifest = _load_dump_manifest(dump_dir)
    originals = _dump_manifest_input_cubins(dump_dir, manifest, force=force)
    for cubin in manifest.get("cubins", []):
        cdir = dump_dir / cubin["dir"]
        current_path = cdir / "cubin.cubin"
        original = originals[cubin["dir"]]
        original_payload = original["payload"]
        if not isinstance(original_payload, bytes):
            raise ValueError(f"{dump_dir / 'manifest.json'}: internal original cubin payload error")
        if current_path.read_bytes() == original_payload:
            continue

        src_info = _cubins._inspect_raw_cubin(current_path)
        target_sm = cubin.get("sm")
        source_sm = src_info.get("sm")
        if not isinstance(source_sm, int) or not isinstance(target_sm, int):
            raise ValueError(
                f"{current_path}: could not compare replacement SM {source_sm!r} with target SM {target_sm!r}"
            )
        if source_sm != target_sm:
            raise ValueError(f"{current_path}: replacement is sm_{source_sm}, but {cubin['dir']} is sm_{target_sm}")

        map_files = sorted(cdir.glob("*.map"))
        if map_files:
            names = ", ".join(path.name for path in map_files)
            raise ValueError(
                f"{cdir}: whole-cubin replacement cannot be combined with kernel-level edit files: {names}; "
                "remove them or install the kernel edit instead"
            )

        original_kernels = original["kernels"]
        if not isinstance(original_kernels, dict):
            raise ValueError(f"{dump_dir / 'manifest.json'}: internal original kernel payload error")
        _cubins._validate_clean_workspace_sass_files(
            dump_dir, cubin, original_kernels, action="replacement",
        )
        _cubins._validate_clean_workspace_human_views_for_cubin(dump_dir, cubin, action="replacement")
        for kernel in cubin.get("kernels", []):
            bin_path = cdir / kernel["bin"]
            if not bin_path.is_file():
                raise ValueError(f"{bin_path}: missing kernel bin before whole-cubin replacement")
            expected = original_kernels.get(kernel["name"])
            if expected is None:
                raise ValueError(
                    f"{dump_dir / 'manifest.json'}: input cubin {cubin['idx']} no longer contains manifest kernel "
                    f"{kernel['name']!r}; re-dump before applying"
                )
            if bin_path.read_bytes() != expected:
                raise ValueError(
                    f"{bin_path}: changed kernel bin would be ignored by whole-cubin replacement; "
                    "apply or discard kernel-level edits before replacing cubin.cubin"
                )


def _reject_kernel_level_access_to_replaced_cubin(dump_dir: Path, cubin: dict, *, action: str) -> None:
    manifest = _load_dump_manifest(dump_dir)
    originals = _dump_manifest_input_cubins(dump_dir, manifest, force=False)
    original = originals.get(cubin["dir"])
    if original is None:
        raise ValueError(f"{dump_dir / 'manifest.json'}: input no longer has cubin dir {cubin['dir']!r}")
    original_payload = original["payload"]
    if not isinstance(original_payload, bytes):
        raise ValueError(f"{dump_dir / 'manifest.json'}: internal original cubin payload error")
    cubin_path = dump_dir / cubin["dir"] / "cubin.cubin"
    if cubin_path.read_bytes() != original_payload:
        raise ValueError(
            f"{cubin_path}: current cubin.cubin is a whole-cubin replacement; "
            f"{action} would use stale per-kernel .bin files. "
            "Apply and re-dump the replacement before making kernel-level edits"
        )


def _whole_cubin_replacement_dirs(dump_dir: Path, manifest: dict | None = None) -> set[str]:
    if manifest is None:
        manifest = _load_dump_manifest(dump_dir)
    originals = _dump_manifest_input_cubins(dump_dir, manifest, force=False)
    replaced: set[str] = set()
    for cubin in manifest.get("cubins", []):
        original = originals.get(cubin["dir"])
        if original is None:
            raise ValueError(f"{dump_dir / 'manifest.json'}: input no longer has cubin dir {cubin['dir']!r}")
        payload = original["payload"]
        if not isinstance(payload, bytes):
            raise ValueError(f"{dump_dir / 'manifest.json'}: internal original cubin payload error")
        if (dump_dir / cubin["dir"] / "cubin.cubin").read_bytes() != payload:
            replaced.add(cubin["dir"])
    return replaced


def _kernel_names_from_inspected_cubin(cubin: dict, path: Path) -> list[str]:
    kernels = cubin.get("kernels")
    if not isinstance(kernels, list):
        raise ValueError(f"{path}: inspected cubin manifest has no kernels list")
    names: list[str] = []
    for idx, kernel in enumerate(kernels):
        if not isinstance(kernel, dict):
            raise ValueError(f"{path}: inspected cubin kernels[{idx}] must be an object")
        name = kernel.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path}: inspected cubin kernels[{idx}].name must be a non-empty string")
        names.append(name)
    return names


def _kernel_set_diff(manifest_kernels: list[str], replacement_kernels: list[str]) -> dict[str, object]:
    manifest_counts = Counter(manifest_kernels)
    replacement_counts = Counter(replacement_kernels)
    added = sorted((replacement_counts - manifest_counts).elements())
    removed = sorted((manifest_counts - replacement_counts).elements())
    same_order = manifest_kernels == replacement_kernels
    same_multiset = manifest_counts == replacement_counts
    if same_order:
        status = "same"
    elif same_multiset:
        status = "reordered"
    elif not manifest_kernels and replacement_kernels:
        status = "added"
    elif manifest_kernels and not replacement_kernels:
        status = "removed"
    else:
        status = "changed"
    return {
        "manifest_kernels": manifest_kernels, "replacement_kernels": replacement_kernels,
        "kernel_set_status": status, "kernel_set_same": same_order,
        "kernel_set_same_multiset": same_multiset, "kernel_set_added": added,
        "kernel_set_removed": removed,
    }


def _kernel_list_text(names: object) -> str:
    if isinstance(names, list):
        return ",".join(str(name) for name in names) or "-"
    return "-"


def _dump_cubin_rows(dump_dir: Path) -> list[dict[str, object]]:
    manifest = _load_dump_manifest(dump_dir)
    replaced_dirs = _whole_cubin_replacement_dirs(dump_dir, manifest)
    rows: list[dict[str, object]] = []
    for cubin in manifest.get("cubins", []):
        cubin_dir = cubin["dir"]
        cubin_path = dump_dir / cubin_dir / "cubin.cubin"
        manifest_kernels = [kernel["name"] for kernel in cubin.get("kernels", [])]
        replaced = cubin_dir in replaced_dirs
        if cubin_dir in replaced_dirs:
            inspected = _cubins._inspect_raw_cubin(cubin_path)
            active_names = _kernel_names_from_inspected_cubin(inspected, cubin_path)
            active_sm = inspected.get("sm")
        else:
            active_names = manifest_kernels
            active_sm = cubin.get("sm")
        current_size = cubin_path.stat().st_size
        rows.append(
            {
                "cubin_idx": cubin["idx"], "cubin_dir": cubin_dir, "sm": cubin.get("sm"),
                "compression": cubin.get("compression"), "slot_size": cubin.get("slot_size"),
                "manifest_cubin_size": cubin.get("cubin_len"), "current_cubin_size": current_size,
                "manifest_kernels": manifest_kernels,
                "manifest_kernel_count": len(manifest_kernels), "whole_cubin_replaced": replaced,
                "kernel_level_stale": replaced,
                "status": "whole-cubin-replaced" if replaced else "ok",
                "active_kernels": active_names, "active_kernel_count": len(active_names),
                "active_sm": active_sm, "active_cubin_size": current_size,
            }
        )
    return rows


def _dump_kernel_rows(dump_dir: Path) -> list[dict[str, object]]:
    manifest = _load_dump_manifest(dump_dir)
    active_by_dir = {row["cubin_dir"]: row for row in _dump_cubin_rows(dump_dir)}
    rows: list[dict[str, object]] = []
    for cubin in manifest.get("cubins", []):
        cubin_dir = cubin["dir"]
        active = active_by_dir[cubin_dir]
        for kernel in cubin.get("kernels", []):
            rows.append(
                {
                    "cubin_idx": cubin["idx"], "cubin_dir": cubin_dir, "sm": cubin.get("sm"),
                    "kernel": kernel["name"], "bin": f"{cubin_dir}/{kernel['bin']}",
                    "whole_cubin_replaced": active["whole_cubin_replaced"],
                    "kernel_level_stale": active["kernel_level_stale"], "status": active["status"],
                    "active_kernels": active["active_kernels"],
                    "active_kernel_count": active["active_kernel_count"],
                    "active_sm": active["active_sm"],
                    "active_cubin_size": active["active_cubin_size"],
                }
            )
    return rows


def _iter_existing_kernel_maps(dump_dir: Path):
    manifest = _load_dump_manifest(dump_dir)
    for cubin in manifest.get("cubins", []):
        cubin_dir = cubin["dir"]
        cdir = dump_dir / cubin_dir
        for kernel in cubin.get("kernels", []):
            bin_name = kernel["bin"]
            map_path = cdir / f"{bin_name.removesuffix('.bin')}.map"
            if map_path.exists():
                yield cubin_dir, cdir, kernel, bin_name, map_path


def _validate_map_identities(dump_dir: Path) -> None:
    original_kernels_by_cubin: dict[str, dict[str, bytes]] = {}
    for cubin_dir, cdir, kernel, bin_name, map_path in _iter_existing_kernel_maps(dump_dir):
        identity = _read_map_identity(map_path)
        expected = {
            "source_bin": f"{cubin_dir}/{bin_name}", "source_kernel": kernel["name"],
            "source_cubin_dir": cubin_dir, "source_len": str(kernel["orig_len"]),
        }
        for key, value in expected.items():
            if identity.get(key) != value:
                raise ValueError(
                    f"{map_path}: qrc map identity {key.replace('_', '-')} mismatch: "
                    f"expected {value!r}, got {identity.get(key)!r}"
                )
        if cubin_dir not in original_kernels_by_cubin:
            original_kernels_by_cubin[cubin_dir] = _dump_original_cubin_kernels(cdir / "cubin.cubin")
        original = original_kernels_by_cubin[cubin_dir].get(kernel["name"])
        if original is None:
            raise ValueError(f"{map_path}: original cubin no longer contains kernel {kernel['name']!r}")
        got_len = len(original)
        if got_len != kernel["orig_len"]:
            raise ValueError(
                f"{map_path}: manifest original length {kernel['orig_len']} disagrees with cubin body {got_len}"
            )
        got_sha = _tools._sha256_bytes(original)
        if identity["source_sha256"] != got_sha:
            raise ValueError(
                f"{map_path}: qrc map source-sha256 mismatch: expected {got_sha}, got {identity['source_sha256']}"
            )


def _validate_map_for_kernel_install(
    map_path: Path, new_len: int, cubin_dir: str, bin_name: str, kernel: dict, cubin_path: Path,
) -> dict[int, int]:
    orig_len = int(kernel["orig_len"])
    identity = _read_map_identity(map_path)
    expected = {
        "source_bin": f"{cubin_dir}/{bin_name}", "source_kernel": kernel["name"],
        "source_cubin_dir": cubin_dir, "source_len": str(orig_len),
    }
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError(
                f"{map_path}: qrc map identity {key.replace('_', '-')} mismatch: "
                f"expected {value!r}, got {identity.get(key)!r}"
            )
    original = _dump_original_cubin_kernels(cubin_path).get(kernel["name"])
    if original is None:
        raise ValueError(f"{map_path}: original cubin no longer contains kernel {kernel['name']!r}")
    got_len = len(original)
    if got_len != orig_len:
        raise ValueError(f"{map_path}: manifest original length {orig_len} disagrees with cubin body {got_len}")
    got_sha = _tools._sha256_bytes(original)
    if identity["source_sha256"] != got_sha:
        raise ValueError(
            f"{map_path}: qrc map source-sha256 mismatch: expected {got_sha}, got {identity['source_sha256']}"
        )
    return _changes._parse_map_remap(map_path, new_len, orig_len)


# How long one `cuobjdump -elf` may run. A run takes about 0.2 s, and 30 s is KernelBox's own
# cuobjdump limit (kernelbox/_compiled_view.py). It is below the 60 s hard timeout of a hermetic
# KernelScope op (serve/op_table.py), so a hung tool is refused by name instead of holding its
# lane worker.
_CUOBJDUMP_TIMEOUT_S = 30


def _run_cuobjdump(path: Path, argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    """``subprocess.run(argv, **kwargs)`` within :data:`_CUOBJDUMP_TIMEOUT_S`. A run past it raises
    the ValueError that a failed inspection of ``path`` raises."""
    try:
        return subprocess.run(argv, timeout=_CUOBJDUMP_TIMEOUT_S, **kwargs)
    except subprocess.TimeoutExpired:
        raise ValueError(f"could not inspect {path} with {argv[0]} -elf: it ran longer than "
                         f"{_CUOBJDUMP_TIMEOUT_S} s") from None


def _cuobjdump_elf(path: Path) -> str:
    return _cuobjdump_elf_keyed(path)[1]


def _cuobjdump_elf_keyed(path: Path, snapshot=None) -> tuple:
    cuobjdump = _tools.locate_cuobjdump()
    # keyed by content: every ktime shard dumps the same cubin into its own directory (0.19 s per
    # cuobjdump)
    (_rp, size, sha), data = snapshot if snapshot is not None else _files._cached_file(path)
    cache_key = ((size, sha), _tools._file_stat_cache_key(cuobjdump))
    cached = _S().cuobjdump_elf.get(cache_key)
    if cached is not None:
        return cache_key, cached
    # cuobjdump reads a private copy, so a swapped file cannot plant another cubin's listing under this
    # key. On Linux the copy is a memfd, as nvdisasm's cold input is (rsi_core.nvdisasm), so a tool
    # sandbox that grants no temp dir (KernelScope's public serve) still lets cuobjdump read it.
    fd = -1
    if sys.platform.startswith("linux") and hasattr(os, "memfd_create"):
        with contextlib.suppress(OSError):          # refused by a sandbox: use a file
            fd = os.memfd_create("cuobjdump-input")
    if fd >= 0:
        try:
            with os.fdopen(os.dup(fd), "wb") as handle:
                handle.write(data)
            proc = _run_cuobjdump(
                path, [str(cuobjdump), "-elf", f"/proc/self/fd/{fd}"], check=False, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, pass_fds=(fd,),
            )
        finally:
            os.close(fd)
    else:
        import tempfile
        fd, tmp = tempfile.mkstemp(prefix=".cuobjdump-", suffix=".cubin")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            proc = _run_cuobjdump(
                path, [str(cuobjdump), "-elf", tmp], check=False, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
    if proc.returncode:
        raise ValueError(f"could not inspect {path} with {cuobjdump} -elf:\n{proc.stdout}")
    _session.memo_put(_S().cuobjdump_elf, cache_key, proc.stdout)
    return cache_key, proc.stdout


_NV_INFO_RE = re.compile(r"^\.nv\.info(?:\.(\S+))?$")
_ELF_ROW_RE = re.compile(r"^<0x[0-9a-fA-F]+>$")
_INDIRECT_RE = re.compile(
    r"Offset of Indirect Branch:\s*(0x[0-9a-fA-F]+|\d+)\s+Number of targets:\s*(\d+)")
_TARGET_RE = re.compile(r"0x[0-9a-fA-F]+|\b\d+\b")


def _parse_indirect_branch_targets_cuobjdump(cubin_path: Path, snapshot) -> dict[str, list[tuple[int, list[int]]]]:
    key, out = _cuobjdump_elf_keyed(cubin_path, snapshot)
    memo = _S().indirect_targets
    records = memo.get(key)
    if records is None:
        records = _session.memo_put(memo, key, _parse_indirect_listing(cubin_path, out))
    return {k: [(b, list(t)) for b, t in v] for k, v in records.items()}


def _parse_indirect_branch_targets_native(data: bytes):
    from rsi_core import cudaparsers_native as _cn
    dumped = _cn.dump_cubin_mem(data)
    if dumped is _cn.OUTSIDE or dumped is _cn.REFUSED:
        return dumped
    records: dict[str, list[tuple[int, list[int]]]] = {}
    for k in dumped["kernels"]:
        nvinfo = k["nvinfo"]
        if not nvinfo:
            continue
        parsed = _cn.nvinfo_parse(nvinfo)
        if parsed is _cn.OUTSIDE or parsed is _cn.REFUSED:
            return parsed
        k_recs: list[tuple[int, list[int]]] = []
        for fmt, attr, body in parsed:
            if attr != 0x34:
                continue
            if fmt != 4:
                return _cn.REFUSED
            q = 0
            while q < len(body):
                if q + 12 > len(body):
                    return _cn.REFUSED
                branch, count = struct.unpack_from("<QI", body, q)
                q += 12
                if count == 0 or q + 4 * count > len(body):
                    return _cn.REFUSED
                targets = list(struct.unpack_from(f"<{count}I", body, q))
                q += 4 * count
                k_recs.append((branch, targets))
        if k_recs:
            records[k["name"]] = k_recs
    return records


def _parse_indirect_branch_targets(cubin_path: Path) -> dict[str, list[tuple[int, list[int]]]]:
    """``{kernel: [(branch, [targets])]}`` from native ELF/nvinfo inspection or ``cuobjdump -elf``,
    memoized by content. Callers get a copy."""
    from rsi_core import cudaparsers_native as _cn
    key, data = _files._cached_file(cubin_path)
    memo = _S().indirect_targets
    cached = memo.get(key)
    if cached is not None and _cn.mode() != "shadow-strict":
        return {k: [(b, list(t)) for b, t in v] for k, v in cached.items()}
    got = _cn.choose(
        "parse_indirect_branch_targets",
        lambda: _parse_indirect_branch_targets_native(data),
        lambda: _parse_indirect_branch_targets_cuobjdump(cubin_path, (key, data)),
    )
    _session.memo_put(memo, key, got)
    return {k: [(b, list(t)) for b, t in v] for k, v in got.items()}


def _parse_indirect_listing(cubin_path: Path, out: str) -> dict[str, list[tuple[int, list[int]]]]:
    records: dict[str, list[tuple[int, list[int]]]] = {}
    current_kernel: str | None = None
    lines = out.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        m_section = _NV_INFO_RE.match(stripped)
        if m_section:
            current_kernel = m_section.group(1)
            i += 1
            continue
        if "Attribute:" not in lines[i] or "EIATTR_INDIRECT_BRANCH_TARGETS" not in lines[i]:
            i += 1
            continue
        if current_kernel is None:
            i += 1
            continue
        i += 1
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if _ELF_ROW_RE.match(stripped) or stripped.startswith("."):
                break
            m_branch = _INDIRECT_RE.search(line)
            if not m_branch:
                i += 1
                continue
            branch = int(m_branch.group(1), 0)
            target_count = int(m_branch.group(2), 10)
            targets: list[int] = []
            i += 1
            while i < len(lines) and len(targets) < target_count:
                target_line = lines[i]
                if "Targets:" in target_line:
                    target_text = target_line.split("Targets:", 1)[1]
                elif targets:
                    target_text = target_line
                else:
                    i += 1
                    continue
                targets.extend(int(x, 0) for x in _TARGET_RE.findall(target_text))
                i += 1
            if len(targets) != target_count:
                raise ValueError(
                    f"{cubin_path}: could not parse all indirect branch targets for "
                    f"{current_kernel} branch 0x{branch:x}; expected {target_count}, got {len(targets)}"
                )
            records.setdefault(current_kernel, []).append((branch, targets[:target_count]))
        continue
    return records


def _indirect_targets_for_decompile(
    cubin_path: Path, kernel: str, body_len: int, *, require: bool = True,
) -> dict[int, list[int]]:
    records_by_kernel = _parse_indirect_branch_targets(cubin_path)
    if kernel not in records_by_kernel:
        if not require:
            return {}
        available = ", ".join(sorted(records_by_kernel)) or "(none)"
        raise SystemExit(
            f"{cubin_path}: no EIATTR_INDIRECT_BRANCH_TARGETS for kernel {kernel!r}; "
            f"available kernels with indirect targets: {available}"
        )
    out: dict[int, list[int]] = {}
    for branch, targets in records_by_kernel[kernel]:
        if branch % 16 or not (0 <= branch < body_len):
            raise SystemExit(f"{cubin_path}: indirect branch pc 0x{branch:x} is outside body length 0x{body_len:x}")
        for target in targets:
            if target % 16 or not (0 <= target < body_len):
                raise SystemExit(f"{cubin_path}: indirect target 0x{target:x} is outside body length 0x{body_len:x}")
        if branch in out:
            raise SystemExit(f"{cubin_path}: duplicate indirect target record for branch 0x{branch:x}")
        out[branch] = targets
    return out


def _parse_map_uint(value: str, bits: int) -> int | None:
    if value.startswith("0x"):
        digits = value[2:]
        base = 16
    else:
        digits = value
        base = 10
    if not digits:
        return None
    if base == 16:
        if not re.fullmatch(r"[0-9a-fA-F]+", digits):
            return None
    elif not re.fullmatch(r"[0-9]+", digits):
        return None
    out = int(digits, base)
    if out >= (1 << bits):
        return None
    return out


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import provenance as _provenance  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import status as _status  # noqa: E402
from kerneltools.sassedit import cubins as _cubins  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
