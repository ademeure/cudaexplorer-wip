"""Shared helpers for capture script artifact generation."""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from torch_graph.kbox_render import render
from torch_graph.op_dump import dump_grouped_tensors


def dump_capture_bundle(
    capture: Any,
    *,
    output_dir: str | Path,
    stem: str,
    which: str,
    kbox_section: str | None = None,
    group_by: tuple[str, ...] = ("line", "module"),
    include_params: bool = True,
    stats: bool = True,
) -> dict[str, Any]:
    """Dump H5/scripts/kbox artifacts for one capture bundle."""
    outdir = Path(output_dir)
    h5_path = outdir / f"{stem}.h5"
    scripts_dir = outdir / f"{stem}_scripts"
    kbox_dir = outdir / f"{stem}_kbox"

    dump_grouped_tensors(
        capture,
        str(h5_path),
        group_by=list(group_by),
        which=which,
        include_params=include_params,
        stats=stats,
        scripts_dir=str(scripts_dir),
    )
    generated = render(str(h5_path), "unique", out=str(kbox_dir),
                       section=kbox_section)

    return {
        "stem": stem,
        "which": which,
        "h5_path": str(h5_path),
        "scripts_dir": str(scripts_dir),
        "kbox_dir": str(kbox_dir),
        "kbox_section": kbox_section,
        "generated_scripts": generated,
        "generated_script_count": len(generated),
    }


def write_capture_manifest(
    *,
    output_dir: str | Path,
    capture_name: str,
    capture_mode: str,
    capture_args: dict[str, Any],
    tool_repo_path: str | Path,
    source_repo_path: str | Path,
    artifacts: dict[str, Any],
    bundles: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Write a small machine-readable manifest for one output tree."""
    outdir = Path(output_dir)
    manifest_path = outdir / "capture_manifest.json"
    bundle_map = bundles or {}
    payload = {
        "schema": "torch_graph.capture_manifest/v1",
        "capture_name": capture_name,
        "capture_mode": capture_mode,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tool_repo": _git_snapshot(tool_repo_path),
        "source_repo": _git_snapshot(source_repo_path),
        "capture_args": capture_args,
        "artifacts": {
            name: _artifact_entry(value, root=outdir)
            for name, value in sorted(artifacts.items())
            if value is not None
        },
        "bundles": {
            name: _bundle_entry(bundle, root=outdir)
            for name, bundle in sorted(bundle_map.items())
        },
        "profiler_entrypoints": _profiler_entrypoints(bundle_map, root=outdir),
        "output_summary": _output_summary(outdir),
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return str(manifest_path)


def _artifact_entry(value: Any, *, root: Path) -> Any:
    if isinstance(value, (str, os.PathLike)):
        return _path_entry(Path(value), root=root)
    if isinstance(value, dict):
        return {
            key: _artifact_entry(item, root=root)
            for key, item in sorted(value.items())
            if item is not None
        }
    if isinstance(value, list):
        return [_artifact_entry(item, root=root) for item in value]
    return value


def _bundle_entry(bundle: dict[str, Any], *, root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ("stem", "which", "kbox_section", "generated_script_count"):
        if key in bundle:
            result[key] = bundle[key]
    for key in ("h5_path", "scripts_dir", "kbox_dir"):
        if bundle.get(key):
            result[key] = _path_entry(Path(bundle[key]), root=root)
    if bundle.get("generated_scripts"):
        result["generated_scripts"] = [
            _path_entry(Path(path), root=root) for path in bundle["generated_scripts"]
        ]
    return result


def _path_entry(path: Path, *, root: Path) -> dict[str, Any]:
    resolved = path.resolve()
    entry: dict[str, Any] = {
        "path": str(resolved),
        "relative_path": _safe_relative(resolved, root.resolve()),
        "exists": resolved.exists(),
    }
    if resolved.is_file():
        entry["type"] = "file"
        entry["bytes"] = resolved.stat().st_size
    elif resolved.is_dir():
        files, total_bytes = _dir_stats(resolved)
        entry["type"] = "dir"
        entry["file_count"] = files
        entry["bytes"] = total_bytes
    return entry


def _safe_relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _dir_stats(path: Path) -> tuple[int, int]:
    file_count = 0
    total_bytes = 0
    for subpath in path.rglob("*"):
        if subpath.is_file():
            file_count += 1
            total_bytes += subpath.stat().st_size
    return file_count, total_bytes


_SCHEME_NAME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")


def _sanitize_remote_url(url: str) -> str:
    """Strip embedded credentials, queries, and fragments from a git remote URL.

    An address has a scheme when the text before its first `://` is a scheme name. Its authority
    then ends at the first `/`, `?` or `#` after the `://`, and its host and port follow the
    authority's last `@`. An `@` after the authority's end makes the address ambiguous: a password
    may hold the `/`, `?` or `#`, or a path or query may hold the `@`. Nothing tells the two apart
    and either reading could print part of a secret, so the whole address is replaced by
    `[redacted]`. Otherwise the scheme, host and path are kept and the query and fragment dropped.

    Any other address is read as scp-style `user@host:path`, which keeps what follows the last `@`
    before the first `/` that a `:` comes after. With no such `@`, an address that still holds both
    `://` and an `@` fits neither reading (one remote helper inside another, or a name before the
    `://` that is no scheme), so it is replaced by `[redacted]` too. Anything else, as `host:repo@v1`
    or a local path, stays as it is. One form is not seen: `user:pa/ss@host:repo`, a password with a
    `/` in an scp-style address, has the shape of `host:org/repo@v1`. git reads it as a path on the
    host `user`, so it is not a credential git would send."""
    prefix, target = "", url
    if "::" in url:
        head, tail = url.split("::", 1)
        if _SCHEME_NAME.fullmatch(head):
            prefix, target = f"{head}::", tail

    scheme, sep, rest = target.partition("://")
    if sep and _SCHEME_NAME.fullmatch(scheme):
        authority = re.match(r"[^/?#]*", rest).group()
        after = rest[len(authority):]
        if "@" in after:
            return f"{prefix}{scheme}://[redacted]"
        host = authority.rpartition("@")[2]
        # The path when the authority ended at a `/`, and nothing when it ended at a `?` or `#`.
        path = re.split(r"[?#]", after, maxsplit=1)[0]
        return f"{prefix}{scheme}://{host}{path}"

    before_slash = target.split("/", 1)[0]
    for at_idx in reversed([i for i, c in enumerate(before_slash) if c == "@"]):
        if ":" in target[at_idx + 1:]:
            return prefix + re.split(r"[?#]", target[at_idx + 1:], maxsplit=1)[0]
    if "://" in target and "@" in target:
        return f"{prefix}[redacted]"
    return url


def _git_snapshot(path: str | Path) -> dict[str, Any]:
    repo = Path(path).resolve()
    info: dict[str, Any] = {
        "path": str(repo),
        "exists": repo.exists(),
    }
    if not repo.exists():
        return info
    if _git(repo, "rev-parse", "--git-dir")[0] != 0:
        return info

    info["branch"] = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")[1]
    info["commit"] = _git(repo, "rev-parse", "HEAD")[1]
    status_rc, status = _git(repo, "status", "--short", "--untracked-files=all")
    # A failed or timed-out status says nothing about the tree: unknown, not clean.
    info["dirty"] = bool(status) if status_rc == 0 else None
    remote = _git(repo, "config", "--get", "remote.origin.url")[1]
    if remote:
        info["remote"] = _sanitize_remote_url(remote)
    return info


def _git(repo: Path, *args: str) -> tuple[int, str]:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""
    return result.returncode, result.stdout.strip()


def _profiler_entrypoints(
    bundles: dict[str, dict[str, Any]],
    *,
    root: Path,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for bundle_name, bundle in bundles.items():
        kbox_dir = bundle.get("kbox_dir")
        if not kbox_dir:
            continue
        data_dir = Path(kbox_dir) / "data"
        if not data_dir.exists():
            continue
        grouped: dict[str, dict[str, Any]] = {}
        for h5_path in sorted(data_dir.rglob("*.h5")):
            driver = _driver_script_for_data(Path(kbox_dir), data_dir, h5_path)
            if driver is None:
                continue
            item = grouped.setdefault(
                str(driver.resolve()),
                {
                    "bundle": bundle_name,
                    "script_path": driver.resolve(),
                    "case_count": 0,
                    "total_data_bytes": 0,
                    "sample_data_paths": [],
                },
            )
            item["case_count"] += 1
            item["total_data_bytes"] += h5_path.stat().st_size
            if len(item["sample_data_paths"]) < 3:
                item["sample_data_paths"].append(str(h5_path.resolve()))

        ranked = sorted(
            grouped.values(),
            key=lambda item: (-item["total_data_bytes"], item["script_path"].name),
        )
        for item in ranked[:3]:
            candidates.append(
                {
                    "bundle": item["bundle"],
                    "script": _path_entry(item["script_path"], root=root),
                    "case_count": item["case_count"],
                    "total_data_bytes": item["total_data_bytes"],
                    "sample_data_paths": [
                        _path_entry(Path(path), root=root) for path in item["sample_data_paths"]
                    ],
                }
            )

    candidates.sort(key=lambda item: (-item["total_data_bytes"], item["bundle"], item["script"]["path"]))
    return candidates[:8]


def _driver_script_for_data(kbox_dir: Path, data_dir: Path, h5_path: Path) -> Path | None:
    rel = h5_path.relative_to(data_dir)
    if len(rel.parts) == 1:
        candidate = kbox_dir / f"{h5_path.stem}.py"
    else:
        candidate = kbox_dir / f"{rel.parts[0]}.py"
    if candidate.exists():
        return candidate
    return None


def _output_summary(output_dir: Path) -> dict[str, Any]:
    file_count = 0
    total_bytes = 0
    for path in output_dir.rglob("*"):
        if path.is_file():
            file_count += 1
            total_bytes += path.stat().st_size
    return {
        "path": str(output_dir.resolve()),
        "file_count": file_count,
        "bytes": total_bytes,
    }
