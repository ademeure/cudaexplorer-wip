"""Build and re-verify an immutable universal-viewer bundle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
import uuid

from universal_viewer_evidence import (
    COHORT_ARTIFACTS, PRIMARY_LINKS, REQUIRED_ASSETS, ViewerError, arch_sort_key, atomic_json,
    canonical_arch, cohort_binds, copy_arch_assets, copy_tree, git_source, gzip_pair,
    json_load, sha256_file, unlink_any, utc_now, validate_arch_assets, validate_cohort_artifact,
    validate_reserved_overrides, validate_rw_evidence, validate_schema, validate_witness)


FORMAT = "cuda-explorer-viewer-bundle-v1"


def inventory(root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel == "bundle-manifest.json" or (path.is_dir() and not path.is_symlink()):
            continue
        if path.is_symlink():
            out[rel] = {"type": "symlink", "target": os.readlink(path)}
        elif path.is_file():
            out[rel] = {"type": "file", "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        else:
            raise ViewerError(f"unsupported bundle entry: {path}")
    return out


def bundle_id(manifest: dict[str, Any]) -> str:
    value = dict(manifest)
    value.pop("bundle_id", None)
    # publication time must not perturb content identity
    value.pop("created_utc", None)
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def seal_bundle(root: Path) -> None:
    # snapshots, not service state; Python is invoked explicitly, so no execute bits
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_symlink():
            continue
        if path.is_dir():
            path.chmod(0o555)
        elif path.is_file():
            path.chmod(0o444)
    root.chmod(0o555)


def unseal(root: Path) -> None:
    """Make a sealed bundle deletable again (shutil.rmtree needs write access to each folder)."""
    for path in [root, *root.rglob("*")]:
        if path.is_dir() and not path.is_symlink():
            path.chmod(0o755)


def select_cohort_artifacts(
    schemas_dir: Path,
    explicit: list[Path],
    schema_hashes: dict[str, str],
) -> list[Path]:
    """The cohort artifacts to bundle: each one named on the command line, which must bind the
    selected schemas, and each one in the schema tree that binds them (cohort_binds). One
    in the tree that was made for another set of architectures is left out with a note, because a
    bundle of fewer architectures is a normal choice."""
    chosen = {path.expanduser().resolve().name: path.expanduser().resolve() for path in explicit}
    for path in explicit:
        if path.name not in COHORT_ARTIFACTS:
            raise ViewerError(f"--cohort-artifact must be one of {sorted(COHORT_ARTIFACTS)}: {path}")
    for name in COHORT_ARTIFACTS:
        found = schemas_dir / name
        if name in chosen or not found.is_file():
            continue
        try:
            payload = json.loads(found.read_bytes())
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ViewerError(f"cannot read cohort artifact {found}: {exc}") from exc
        if cohort_binds(name, payload, schema_hashes):
            chosen[name] = found
        else:
            print(f"universal_viewer: {found} binds another set of schemas, so the bundle leaves it out",
                  file=sys.stderr)
    return [chosen[name] for name in sorted(chosen)]


def audit_modifier_semantics(viewer: Path, tools: Path, schema_paths: list[Path]) -> dict[str, Any]:
    """Run the frozen viewer's own modifier projection (tools/audit_modifier_semantics.mjs) over every
    schema being frozen, and refuse a bundle where it splits a modifier group wrongly."""
    node = shutil.which("node")
    if not node:
        raise ViewerError("the modifier-semantics check needs node in PATH")
    proc = subprocess.run([node, os.fspath(tools / "audit_modifier_semantics.mjs"),
                           "--app", os.fspath(viewer / "app.js"), *map(os.fspath, schema_paths)],
                          text=True, capture_output=True)
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    try:
        report = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        report = None
    if proc.returncode != 0 or not isinstance(report, dict) or not report.get("ok") \
            or report.get("schemas") != len(schema_paths):
        raise ViewerError(f"the modifier-semantics check failed: {proc.stdout[-1000:]} {proc.stderr[-1000:]}")
    return report


def build_bundle(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo.expanduser().resolve()
    repo_sass = repo / "sass-isa"
    source_viewer = repo_sass / "viewer"
    source_tools = repo_sass / "tools"
    if not source_viewer.is_dir() or not source_tools.is_dir():
        raise ViewerError(f"{repo} is not a compatible repository root")
    schemas_dir = (args.schemas or repo_sass / "schemas").expanduser().resolve()

    schema_arches = {canonical_arch(a) for a in args.arch}
    if not schema_arches:
        raise ViewerError("provide at least one --arch")
    ordered_arches = sorted(schema_arches, key=arch_sort_key)
    primary = canonical_arch(args.primary) if args.primary else ordered_arches[0]
    if primary not in schema_arches:
        raise ViewerError(f"primary architecture {primary} is not one of --arch")

    out = args.out.expanduser().resolve()
    if out.exists():
        raise ViewerError(f"bundle destination already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.with_name(f".{out.name}.{uuid.uuid4().hex}.staging")

    try:
        copy_tree(source_viewer, stage / "viewer")
        copy_tree(source_tools, stage / "tools")
        schemas_root = stage / "schemas"
        schemas_root.mkdir(parents=True)
        # the checkout's flat copies of primary assets; the bundle links them to its primary's below
        for name in ("schema.json", *PRIMARY_LINKS):
            for candidate in (stage / "viewer" / name, stage / "viewer" / f"{name}.gz"):
                if candidate.exists() or candidate.is_symlink():
                    unlink_any(candidate)

        schema_records: dict[str, Any] = {}
        selected_schemas: dict[str, dict[str, Any]] = {}
        selected_hashes: dict[str, str] = {}
        for arch in ordered_arches:
            source_dir = schemas_dir / arch
            arch_dir = schemas_root / arch
            arch_dir.mkdir()
            target_schema = arch_dir / "schema.json"
            validate_schema(source_dir / "schema.json", arch)
            shutil.copy2(source_dir / "schema.json", target_schema)
            # later checks bind the frozen bytes, not a source that could change
            schema = validate_schema(target_schema, arch)
            schema_gz = gzip_pair(target_schema)
            schema_sha = sha256_file(target_schema)
            selected_schemas[arch] = schema
            selected_hashes[arch] = schema_sha
            assets = copy_arch_assets(source_dir, arch, arch_dir)
            validate_arch_assets(arch_dir, arch, schema_sha)
            rw_evidence = validate_rw_evidence(arch_dir, arch, schema, schema_sha)
            reserved_overrides = validate_reserved_overrides(
                arch_dir / "reserved_overrides.json", arch, schema, schema_sha)
            witness = validate_witness(source_dir / "witnesses.json", arch, schema_sha)
            shutil.copy2(source_dir / "witnesses.json", arch_dir / "witnesses.json")
            witness["path"] = f"schemas/{arch}/witnesses.json"
            witness["sha256"] = sha256_file(arch_dir / "witnesses.json")
            schema_records[arch] = {
                "source": os.fspath(source_dir / "schema.json"),
                "sha256": schema_sha,
                "bytes": target_schema.stat().st_size,
                "gzip_sha256": hashlib.sha256(schema_gz).hexdigest(),
                "gzip_bytes": len(schema_gz),
                "variants": len(schema["variants"]),
                "assets": assets,
                "reserved_overrides": reserved_overrides,
                "rw_evidence": rw_evidence,
                "witnesses": witness,
            }

        modifier_semantics = audit_modifier_semantics(
            stage / "viewer", stage / "tools", [schemas_root / arch / "schema.json" for arch in ordered_arches])

        cohort_records: dict[str, Any] = {}
        for source in select_cohort_artifacts(schemas_dir, args.cohort_artifact, selected_hashes):
            raw, record = validate_cohort_artifact(source, selected_schemas, selected_hashes)
            (schemas_root / source.name).write_bytes(raw)
            cohort_records[source.name] = record

        (stage / "schema.json").symlink_to(Path("schemas") / primary / "schema.json")
        (stage / "schema.json.gz").symlink_to(Path("schemas") / primary / "schema.json.gz")
        (stage / "viewer" / "schema.json").symlink_to(Path("..") / "schema.json")
        (stage / "viewer" / "schema.json.gz").symlink_to(Path("..") / "schema.json.gz")
        for name in PRIMARY_LINKS:
            for suffix in ("", ".gz"):
                if (schemas_root / primary / f"{name}{suffix}").is_file():
                    (stage / "viewer" / f"{name}{suffix}").symlink_to(
                        Path("..") / "schemas" / primary / f"{name}{suffix}")

        # no copied symlink may escape the immutable root
        for path in stage.rglob("*"):
            if path.is_symlink():
                resolved = path.resolve()
                try:
                    resolved.relative_to(stage.resolve())
                except ValueError as exc:
                    raise ViewerError(f"bundle symlink escapes root: {path} -> {resolved}") from exc

        manifest: dict[str, Any] = {
            "format": FORMAT,
            "created_utc": utc_now(),
            "source": git_source(repo),
            "primary_arch": primary,
            "schema_arches": ordered_arches,
            "schemas": schema_records,
            "cohort_artifacts": cohort_records,
            "modifier_semantics": modifier_semantics,
            "files": inventory(stage),
        }
        manifest["bundle_id"] = bundle_id(manifest)
        atomic_json(stage / "bundle-manifest.json", manifest, mode=0o444)
        seal_bundle(stage)
        os.replace(stage, out)
    except BaseException:
        if stage.exists():
            unseal(stage)
            shutil.rmtree(stage)
        raise

    print(json.dumps({
        "ok": True,
        "bundle": os.fspath(out),
        "bundle_id": manifest["bundle_id"],
        "primary_arch": primary,
        "schema_arches": ordered_arches,
        "cohort_artifacts": sorted(cohort_records),
    }, sort_keys=True))
    return manifest


def read_and_verify_bundle(bundle: Path) -> dict[str, Any]:
    """The bundle's manifest, once every file matches its inventory and the evidence checks pass
    again on the frozen bytes."""
    bundle = bundle.expanduser().resolve()
    manifest_path = bundle / "bundle-manifest.json"
    manifest = json_load(manifest_path, "bundle manifest")
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ViewerError(f"unsupported bundle manifest: {manifest_path}")
    if manifest.get("bundle_id") != bundle_id(manifest):
        raise ViewerError("bundle manifest identity is corrupt")
    expected = manifest.get("files")
    if not isinstance(expected, dict):
        raise ViewerError("bundle manifest has no file inventory")
    actual = inventory(bundle)
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ViewerError(f"bundle inventory drift (missing={missing[:10]}, extra={extra[:10]})")
    for rel, want in expected.items():
        if actual[rel] != want:
            raise ViewerError(f"bundle file identity changed: {rel}")

    schema_arches = manifest.get("schema_arches")
    records = manifest.get("schemas")
    if not isinstance(schema_arches, list) or not schema_arches or not isinstance(records, dict) \
            or set(records) != set(schema_arches):
        raise ViewerError("bundle architecture list is inconsistent")
    schemas: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for arch in schema_arches:
        canonical_arch(arch)
        arch_dir = bundle / "schemas" / arch
        schema = validate_schema(arch_dir / "schema.json", arch)
        schema_sha = sha256_file(arch_dir / "schema.json")
        record = records[arch]
        for name in REQUIRED_ASSETS:
            if not (arch_dir / name).is_file():
                raise ViewerError(f"{arch}: bundle lacks raw {name}")
        if record.get("rw_evidence") != validate_rw_evidence(arch_dir, arch, schema, schema_sha):
            raise ViewerError(f"{arch}: bundle R/W evidence provenance is inconsistent")
        if record.get("reserved_overrides") != validate_reserved_overrides(
                arch_dir / "reserved_overrides.json", arch, schema, schema_sha):
            raise ViewerError(f"{arch}: bundle reserved-overrides provenance is inconsistent")
        validate_witness(arch_dir / "witnesses.json", arch, schema_sha)
        schemas[arch], hashes[arch] = schema, schema_sha

    cohort = manifest.get("cohort_artifacts")
    if not isinstance(cohort, dict):
        raise ViewerError("bundle cohort-artifact provenance is malformed")
    for name in COHORT_ARTIFACTS:
        path = bundle / "schemas" / name
        if name not in cohort:
            if path.is_file():
                raise ViewerError(f"bundle has {name} without admitted provenance")
            continue
        _raw, actual = validate_cohort_artifact(path, schemas, hashes)
        actual["source"] = cohort[name].get("source")
        if cohort[name] != actual:
            raise ViewerError(f"bundle {name} provenance does not match the file")

    primary = canonical_arch(str(manifest.get("primary_arch") or ""))
    if primary not in schema_arches:
        raise ViewerError("bundle primary architecture has no schema")
    return manifest
