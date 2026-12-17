"""Shared helpers and the evidence checks a universal-viewer bundle must pass.

A bundle holds one schema tree's architectures: each one's schema.json and the sidecars that
sass-isa/tools/served_assets.py registers. The optional cross-architecture artifacts beside them
(xarch_verdicts.json, xarch_adjudication.json, modifier_xarch_evidence.json) are bundled only when
they bind exactly the bundled schemas.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Iterable
import zlib

from rsi_core.io import atomic_write_json  # scripts/rsi_core -> ../core/rsi_core


ARCH_RE = re.compile(r"sm_[0-9]+[a-z]?\Z")
WITNESS_CONTRACT = "sass-isa-certified-default-witness-v1"
XARCH_FORMAT = "sass-isa-xarch-verdicts-v1"
XARCH_FIXED_STATUSES = frozenset({
    "present",
    "oracle_decodes_unmodeled",
    "oracle_refuses",
    "oracle_confirmed_not_present",
    "unprobed",
})
# The optional files beside the per-arch folders that describe the whole cohort, with the format each
# declares in _meta.format. Each binds every bundled schema by _meta.schema_sha256.
COHORT_ARTIFACTS = {
    "xarch_verdicts.json": XARCH_FORMAT,
    "xarch_adjudication.json": "sass-isa-xarch-adjudication-v1",
    "modifier_xarch_evidence.json": "sass-isa-modifier-xarch-evidence-v1",
}


def _served_assets():
    """sass-isa/tools/served_assets.py, the registry of the files the viewer serves per arch."""
    path = Path(__file__).resolve().parent.parent / "sass-isa" / "tools" / "served_assets.py"
    spec = importlib.util.spec_from_file_location("served_assets", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The served per-arch rows, a .gz row under its plain name. schema.json travels on its own, and
# witnesses.json (served from the witness root) is checked by validate_witness.
_ARCH_ROWS = {a.name.removesuffix(".gz"): a for a in _served_assets().rows("arch")
              if a.served is True and a.name != "schema.json"}
ARCH_ASSETS = tuple(sorted(_ARCH_ROWS))
REQUIRED_ASSETS = tuple(n for n in ARCH_ASSETS if _ARCH_ROWS[n].required)
RW_EVIDENCE_ASSETS = ("rw_synth.json", "rw_annotations.json")
# viewer-root URLs that serve the primary arch's rows
PRIMARY_LINKS = (
    "pipes.json",
    "samples.json",
    "descriptions.json",
    "modifier_names.json",
    "variant_pipes.json",
    "unverified.json",
    "ptx_correlation.json",
    "tileir_correlation.json",
)


class ViewerError(RuntimeError):
    pass


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_arch(value: str) -> str:
    arch = value.strip().lower()
    if not ARCH_RE.fullmatch(arch):
        raise ViewerError(f"invalid architecture {value!r}; expected sm_###")
    return arch


def arch_sort_key(arch: str) -> tuple[int, str]:
    match = re.match(r"sm_([0-9]+)", arch)
    if match is None:
        raise ViewerError(f"invalid architecture {arch!r}; expected sm_###")
    return int(match.group(1)), arch


def parse_arch_path(value: str) -> tuple[str, Path]:
    raw_arch, sep, raw_path = value.partition("=")
    if not sep or not raw_path.strip():
        raise argparse.ArgumentTypeError("expected ARCH=PATH")
    try:
        arch = canonical_arch(raw_arch)
    except ViewerError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return arch, Path(raw_path).expanduser().resolve()


def unique_map(items: Iterable[tuple[str, Path]], noun: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for arch, path in items:
        if arch in out:
            raise ViewerError(f"duplicate {noun} for {arch}")
        out[arch] = path
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_load(path: Path, noun: str | None = None) -> Any:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ViewerError(f"cannot read {noun or 'JSON'} {path}: {exc}") from exc


def atomic_json(path: Path, value: Any, mode: int = 0o600) -> None:
    """The viewer's JSON format (sorted keys, indent 2, a final newline), flushed, created with
    ``mode`` minus the umask."""
    atomic_write_json(path, value, sort_keys=True, indent=2, newline=True, create_mode=mode,
                      mkdir=True)


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parent.parent


def git_source(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", os.fspath(repo), *args],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "repo": os.fspath(repo),
        "commit": commit,
        "tracked_dirty": bool(status) if status is not None else None,
    }


def gzip_pair(path: Path) -> bytes:
    """Write path.gz beside path, deterministically (no name, mtime 0), and return its bytes."""
    raw = path.read_bytes()
    gz_raw = gzip.compress(raw, compresslevel=6, mtime=0)
    path.with_name(path.name + ".gz").write_bytes(gz_raw)
    return gz_raw


def validate_schema(path: Path, expected_arch: str) -> dict[str, Any]:
    if not path.is_file():
        raise ViewerError(f"schema for {expected_arch} is not a file: {path}")
    schema = json_load(path, f"{expected_arch} schema")
    variants = schema.get("variants") if isinstance(schema, dict) else None
    declared = str(schema.get("arch") or "").strip().lower() \
        if isinstance(schema, dict) else ""
    if declared != expected_arch:
        raise ViewerError(f"schema {path} declares {declared!r}, expected {expected_arch}")
    if schema.get("instr_width_bits") != 128:
        raise ViewerError(f"{expected_arch} schema is not 128-bit")
    if not isinstance(variants, dict) or not variants:
        raise ViewerError(f"{expected_arch} schema has no variants")
    return schema


def validate_reserved_overrides(
    path: Path,
    arch: str,
    schema: dict[str, Any],
    schema_sha256: str,
) -> dict[str, Any] | None:
    """Validate the optional sidecar of hidden-default bit values the assembler applies, bound to
    the raw schema bytes; without it assembly falls back to the schema's reserved values."""
    if not path.is_file():
        return None
    data = json_load(path, f"{arch} reserved overrides")
    meta = data.get("_meta") if isinstance(data, dict) else None
    overrides = data.get("overrides") if isinstance(data, dict) else None
    target = meta.get("target_schema") if isinstance(meta, dict) else None
    if (
        not isinstance(meta, dict)
        or str(meta.get("arch") or "").strip().lower() != arch
        or not isinstance(target, dict)
        or target.get("sha256") != schema_sha256
        or not isinstance(overrides, dict)
    ):
        raise ViewerError(f"{arch}: reserved overrides do not bind the selected schema")
    variants = schema.get("variants") or {}
    spans = 0
    for vk, entries in overrides.items():
        if vk not in variants:
            raise ViewerError(f"{arch}: reserved overrides name absent variant {vk}")
        if not isinstance(entries, list) or not entries:
            raise ViewerError(f"{arch}: reserved overrides for {vk} are malformed")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ViewerError(f"{arch}: reserved override for {vk} is not an object")
            start, length, value = (entry.get("start"), entry.get("len"), entry.get("value"))
            if (
                type(start) is not int
                or type(length) is not int
                or type(value) is not int
                or start < 0
                or length <= 0
                or start + length > 128
                or value < 0
                or value >= 1 << length
            ):
                raise ViewerError(
                    f"{arch}: reserved override geometry/value for {vk} "
                    "is malformed")
            spans += 1
    return {
        "path": f"schemas/{arch}/reserved_overrides.json",
        "schema_sha256": schema_sha256,
        "variants": len(overrides),
        "spans": spans,
    }


def validate_witness(path: Path, arch: str, schema_sha256: str | None = None) -> dict[str, Any]:
    """A witness file (one encoding per variant, to show and sample) that declares ``arch``. When it
    carries certified defaults (nvdisasm prints each default as the schema does), each default must
    be well formed, their count must match the certification, and the file must bind
    ``schema_sha256`` when one is given."""
    if not path.is_file():
        raise ViewerError(f"witness file for {arch} is absent: {path}")
    data = json_load(path, f"{arch} witnesses")
    meta = data.get("_meta") if isinstance(data, dict) else None
    vks = data.get("vks") if isinstance(data, dict) else None
    if (
        not isinstance(meta, dict)
        or str(meta.get("arch") or "").strip().lower() != arch
        or not isinstance(vks, dict)
        or not vks
    ):
        raise ViewerError(f"witness file is not a nonempty {arch} artifact: {path}")
    if schema_sha256 is not None and meta.get("schema_sha256") != schema_sha256:
        raise ViewerError(f"{arch} witnesses bind a different schema")
    certification = meta.get("witness_certification")
    certified = isinstance(certification, dict)
    defaults = 0
    if certified:
        if certification.get("contract") != WITNESS_CONTRACT:
            raise ViewerError(f"{arch} witness certification contract is unknown")
        nv_sha = meta.get("nvdisasm_sha256")
        if not isinstance(nv_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", nv_sha):
            raise ViewerError(f"{arch} witness nvdisasm identity is malformed")
        for vk, ent in vks.items():
            default = ent.get("default") if isinstance(ent, dict) else None
            if default is None:
                continue
            if (
                not isinstance(default, dict)
                or default.get("contract") != WITNESS_CONTRACT
                or default.get("vk") != vk
                or not isinstance(default.get("ic_hex"), str)
                or not re.fullmatch(r"[0-9a-f]{32}", default["ic_hex"])
                or not default.get("schema_sass")
                or default.get("schema_sass") != default.get("oracle_sass")
            ):
                raise ViewerError(f"{arch} has a malformed certified default: {vk}")
            defaults += 1
        if defaults != certification.get("defaults"):
            raise ViewerError(f"{arch} witness certification totals disagree")
    return {
        "path": os.fspath(path),
        "vks": len(vks),
        "certified_defaults": certified,
        "defaults": defaults,
        "nvdisasm_sha256": meta.get("nvdisasm_sha256") if certified else None,
    }


def _schema_mnemonics(schemas: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for arch, schema in schemas.items():
        counts: dict[str, int] = {}
        for variant_key, variant in (schema.get("variants") or {}).items():
            if not isinstance(variant, dict):
                raise ViewerError(f"{arch}: schema variant is not an object: {variant_key}")
            name = variant.get("base_name")
            if name is None:
                continue
            if not isinstance(name, str) or not name:
                raise ViewerError(f"{arch}: schema variant has invalid base_name: {variant_key}")
            if name != "SYNTH":
                counts[name] = counts.get(name, 0) + 1
        result[arch] = counts
    return result


def _nonnegative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _validate_xarch_absent_cell(
    *,
    mnemonic: str,
    arch: str,
    cell: dict[str, Any],
    expected_sources: set[str],
) -> None:
    status = cell.get("status")
    rename = (
        status[len("decodes_as:"):]
        if isinstance(status, str) and status.startswith("decodes_as:")
        else None
    )
    if not isinstance(status, str) or (status not in XARCH_FIXED_STATUSES and not rename):
        raise ViewerError(f"cross-arch verdict {mnemonic}/{arch} has invalid status {status!r}")
    if status == "present":
        raise ViewerError(f"cross-arch verdict {mnemonic}/{arch} falsely claims present")

    source_arches = cell.get("source_arches")
    if (
        not isinstance(source_arches, list)
        or any(not isinstance(value, str) for value in source_arches)
        or len(source_arches) != len(set(source_arches))
        or set(source_arches) != expected_sources
    ):
        raise ViewerError(f"cross-arch verdict {mnemonic}/{arch} has wrong source cohort")

    counts = cell.get("counts")
    probes = cell.get("probes")
    if not isinstance(counts, dict) or not isinstance(probes, list):
        raise ViewerError(f"cross-arch verdict {mnemonic}/{arch} lacks counts/probes")
    probed = counts.get("probed")
    same = counts.get("same_mnemonic")
    refused = counts.get("oracle_refuses")
    decoded = counts.get("decodes_as")
    if (
        not all(_nonnegative_int(value) for value in (probed, same, refused))
        or not isinstance(decoded, dict)
        or any(
            not isinstance(name, str)
            or not name
            or not _nonnegative_int(number)
            or number == 0
            for name, number in decoded.items()
        )
        or probed != len(probes)
        or probed != same + refused + sum(decoded.values())
    ):
        raise ViewerError(f"cross-arch verdict {mnemonic}/{arch} has inconsistent evidence")
    for probe in probes:
        if (
            not isinstance(probe, dict)
            or probe.get("source_arch") not in expected_sources
            or not isinstance(probe.get("source_variant"), str)
            or not probe["source_variant"]
            or not _nonnegative_int(probe.get("perturbation"))
            or not isinstance(probe.get("ic_hex"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", probe["ic_hex"])
            or not isinstance(probe.get("source_oracle"), str)
            or not probe["source_oracle"]
            or (
                probe.get("target_oracle") is not None
                and not isinstance(probe.get("target_oracle"), str)
            )
            or (
                probe.get("target_mnemonic") is not None
                and not isinstance(probe.get("target_mnemonic"), str)
            )
        ):
            raise ViewerError(f"cross-arch verdict {mnemonic}/{arch} has malformed probe")

    if status == "unprobed":
        coherent = probed == 0
    elif status == "oracle_decodes_unmodeled":
        coherent = probed > 0 and same > 0
    elif status == "oracle_refuses":
        coherent = probed > 0 and refused == probed
    elif rename is not None:
        coherent = probed > 0 and same == 0 and refused == 0 and decoded == {rename: probed}
    else:
        coherent = (
            status == "oracle_confirmed_not_present"
            and probed > 0
            and same == 0
            and refused != probed
            and not (refused == 0 and len(decoded) == 1)
        )
    if not coherent:
        raise ViewerError(f"cross-arch verdict {mnemonic}/{arch} evidence contradicts {status}")


def validate_xarch_rows(payload: dict[str, Any], schemas: dict[str, dict[str, Any]]) -> int:
    """Check the verdict matrix row by row against the schemas; return its mnemonic count."""
    meta = payload["_meta"]
    rows = payload.get("mnemonics")
    if not isinstance(rows, dict):
        raise ViewerError("cross-arch verdict artifact has no mnemonics table")
    expected_arches = set(schemas)
    arches = meta.get("arches")
    if (
        not isinstance(arches, list)
        or len(arches) != len(set(arches))
        or set(arches) != expected_arches
    ):
        raise ViewerError("cross-arch verdict arches do not exactly match selected schemas")
    oracle_version = meta.get("oracle_version")
    if (
        not isinstance(oracle_version, str)
        or oracle_version.strip().lower() in {"", "none", "null", "unavailable"}
        or oracle_version.strip().lower().startswith("unknown")
    ):
        raise ViewerError("cross-arch verdict artifact lacks a known oracle version")

    by_arch = _schema_mnemonics(schemas)
    # sass-isa/tools/rebind_xarch_evidence.py drops the mnemonics whose variants changed since the
    # verdicts were earned and names them, so they have no row and claim nothing.
    dropped = set((meta.get("rebound") or {}).get("dropped_mnemonics") or ())
    expected_mnemonics = set().union(*(set(values) for values in by_arch.values())) - dropped
    if set(rows) != expected_mnemonics:
        missing = sorted(expected_mnemonics - set(rows))
        extra = sorted(set(rows) - expected_mnemonics)
        raise ViewerError(
            "cross-arch verdict mnemonic union does not match selected schemas "
            f"(missing={missing[:10]}, extra={extra[:10]})")

    for mnemonic, row in rows.items():
        if not isinstance(row, dict) or set(row) != expected_arches:
            raise ViewerError(f"cross-arch verdict row {mnemonic!r} does not cover exact cohort")
        source_arches = {arch for arch, counts in by_arch.items() if mnemonic in counts}
        for arch, cell in row.items():
            if not isinstance(cell, dict):
                raise ViewerError(f"cross-arch verdict {mnemonic}/{arch} is not an object")
            variant_count = by_arch[arch].get(mnemonic, 0)
            if variant_count:
                if cell.get("status") != "present" or cell.get("variant_count") != variant_count:
                    raise ViewerError(
                        f"cross-arch verdict {mnemonic}/{arch} has wrong present count")
            else:
                _validate_xarch_absent_cell(
                    mnemonic=mnemonic, arch=arch, cell=cell, expected_sources=source_arches)
    return len(rows)


def cohort_schema_hashes(payload: Any) -> dict[str, str] | None:
    """The {arch: schema sha256} a cohort artifact binds, or None when it names none."""
    meta = payload.get("_meta") if isinstance(payload, dict) else None
    hashes = meta.get("schema_sha256") if isinstance(meta, dict) else None
    return hashes if isinstance(hashes, dict) else None


def cohort_binds(name: str, payload: Any, schema_sha256: dict[str, str]) -> bool:
    """Whether a cohort artifact binds the selected schemas: every one and no other. Adjudication rows
    bind their own arches (the viewer checks each row), so that file may bind fewer, but each one it
    binds must be a selected schema."""
    bound = cohort_schema_hashes(payload) or {}
    if name == "xarch_adjudication.json":
        return bool(bound) and all(schema_sha256.get(a) == sha for a, sha in bound.items())
    return bound == schema_sha256


def validate_cohort_artifact(
    source: Path,
    schemas: dict[str, dict[str, Any]],
    schema_sha256: dict[str, str],
) -> tuple[bytes, dict[str, Any]]:
    """Load one COHORT_ARTIFACTS file and bind it to exactly the selected schemas. Its _meta must
    declare the format its name implies, the generator and oracle that made it, and schema hashes
    that cohort_binds accepts; the verdict matrix is also checked row by row."""
    source = source.expanduser().resolve()
    expected_format = COHORT_ARTIFACTS.get(source.name)
    if expected_format is None:
        raise ViewerError(f"not a known cohort artifact name: {source.name}")
    if not source.is_file():
        raise ViewerError(f"cohort artifact is not a file: {source}")
    try:
        raw = source.read_bytes()
        payload = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ViewerError(f"cannot read cohort artifact {source}: {exc}") from exc
    meta = payload.get("_meta") if isinstance(payload, dict) else None
    if not isinstance(meta, dict) or meta.get("format") != expected_format:
        raise ViewerError(f"{source.name} does not declare format {expected_format}")
    bound = cohort_schema_hashes(payload) or {}
    if not cohort_binds(source.name, payload, schema_sha256):
        raise ViewerError(f"{source.name} schema hashes do not match the selected schemas")
    for key in ("generator", "oracle"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise ViewerError(f"{source.name} lacks its {key}")
    record = {
        "path": f"schemas/{source.name}",
        "source": os.fspath(source),
        "format": expected_format,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "generator": meta["generator"],
        "oracle": meta["oracle"],
        "schema_sha256": dict(sorted(bound.items())),
    }
    if expected_format == XARCH_FORMAT:
        record["mnemonics"] = validate_xarch_rows(payload, schemas)
    if expected_format == COHORT_ARTIFACTS["modifier_xarch_evidence.json"]:
        record.update(validate_modifier_claims(payload))
    return raw, record


def validate_modifier_claims(payload: dict[str, Any]) -> dict[str, Any]:
    """Check that the modifier witness file's claims agree with the counts and status its _meta
    declares; return them. A complete file has no failed claim."""
    meta, claims = payload["_meta"], payload.get("claims")
    if not isinstance(claims, list) or not all(isinstance(c, dict) for c in claims):
        raise ViewerError("modifier_xarch_evidence.json has no claims list")
    verified = sum(c.get("status") == "verified" for c in claims)
    counts = {"status": meta.get("status"), "claims": len(claims), "verified": verified,
              "failed": len(claims) - verified}
    if counts["status"] not in ("complete", "incomplete") \
            or any(meta.get(k) != counts[k] for k in ("claims", "verified", "failed")) \
            or (counts["status"] == "complete") != (counts["failed"] == 0):
        raise ViewerError(f"modifier_xarch_evidence.json claims disagree with its _meta: {counts}")
    return counts


def copy_tree(source: Path, destination: Path) -> None:
    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {
            name for name in names
            if name == "__pycache__"
            or name == ".pytest_cache"
            or name.endswith((".pyc", ".pyo"))
        }

    shutil.copytree(source, destination, symlinks=False, ignore=ignore, copy_function=shutil.copy2)


def unlink_any(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def read_asset(directory: Path, name: str) -> tuple[Path, bytes] | None:
    """An asset's raw bytes from ``name``, or else from ``name``.gz, or None when neither exists."""
    raw_path = directory / name
    gz_path = directory / f"{name}.gz"
    try:
        if raw_path.is_file():
            return raw_path, raw_path.read_bytes()
        if gz_path.is_file():
            return gz_path, gzip.decompress(gz_path.read_bytes())
    except (OSError, EOFError, zlib.error, gzip.BadGzipFile) as exc:
        raise ViewerError(f"cannot read asset {directory / name}: {exc}") from exc
    return None


def copy_arch_assets(source_dir: Path, arch: str, destination: Path) -> dict[str, dict[str, Any]]:
    """Copy each served asset in ``source_dir`` into ``destination`` both raw and gzipped, since
    the server's loaders open some raw and the page fetches others compressed."""
    if "reserved_overrides.json" not in ARCH_ASSETS and (source_dir / "reserved_overrides.json").exists():
        # the sidecar changes what the bundled assembler encodes, so it may not be left behind
        raise ViewerError(f"{arch}: reserved_overrides.json has no served_assets row; register it")
    copied: dict[str, dict[str, Any]] = {}
    for name in ARCH_ASSETS:
        selected = read_asset(source_dir, name)
        if selected is None:
            continue
        source, raw = selected
        try:
            parsed = json.loads(raw)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ViewerError(f"{arch}: malformed JSON asset {source}: {exc}") from exc
        if not isinstance(parsed, (dict, list)):
            raise ViewerError(f"{arch}: JSON asset is scalar: {source}")
        target = destination / name
        target.write_bytes(raw)
        gz_raw = gzip_pair(target)
        copied[name] = {
            "source": os.fspath(source),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "gzip_sha256": hashlib.sha256(gz_raw).hexdigest(),
            "gzip_bytes": len(gz_raw),
        }
    return copied


def validate_arch_assets(arch_dir: Path, arch: str, schema_sha: str) -> None:
    """Every required served asset is present raw and gzipped, and the ones that name their schema
    or arch name this one."""
    for name in REQUIRED_ASSETS:
        path = arch_dir / name
        gz_path = path.with_name(path.name + ".gz")
        if not path.is_file():
            raise ViewerError(f"{arch}: required served asset is missing: {name}")
        if not gz_path.is_file() or gzip.decompress(gz_path.read_bytes()) != path.read_bytes():
            raise ViewerError(f"{arch}: raw/gzip asset mismatch: {name}")

    attest = json_load(arch_dir / "corpus_attest.json")
    att_meta = attest.get("_meta") if isinstance(attest, dict) else None
    att_meta = att_meta if isinstance(att_meta, dict) else {}
    if (
        str(att_meta.get("arch") or "").lower() != arch
        or att_meta.get("schema_sha256") != schema_sha
    ):
        raise ViewerError(f"{arch}: corpus_attest does not identify this exact schema")

    corr = json_load(arch_dir / "ptx_correlation.json")
    corr_meta = corr.get("meta") if isinstance(corr, dict) else None
    corr_arches = (corr_meta or {}).get("archs") if isinstance(corr_meta, dict) else None
    if not isinstance(corr_arches, (dict, list)) or arch not in corr_arches:
        raise ViewerError(f"{arch}: PTX correlation does not advertise this architecture")
    if not corr.get("sass_to_ptx") or not corr.get("ptx_to_sass"):
        raise ViewerError(f"{arch}: PTX correlation is empty")


def validate_rw_evidence(
    arch_dir: Path,
    arch: str,
    schema: dict[str, Any],
    schema_sha: str,
) -> dict[str, Any]:
    """Require a coherent register read/write synthesis and its viewer annotations, both bound to
    the selected schema."""
    for name in RW_EVIDENCE_ASSETS:
        path = arch_dir / name
        gz_path = path.with_name(path.name + ".gz")
        if not path.is_file() or not gz_path.is_file():
            raise ViewerError(f"{arch}: R/W evidence is missing or split: {name}")
        try:
            expanded = gzip.decompress(gz_path.read_bytes())
        except (OSError, EOFError, zlib.error, gzip.BadGzipFile) as exc:
            raise ViewerError(f"{arch}: cannot decompress R/W evidence {gz_path}: {exc}") from exc
        if expanded != path.read_bytes():
            raise ViewerError(f"{arch}: R/W evidence is missing or split: {name}")

    synth_path = arch_dir / "rw_synth.json"
    synth = json_load(synth_path)
    annotations = json_load(arch_dir / "rw_annotations.json")
    variants = schema.get("variants")
    meta = synth.get("_meta") if isinstance(synth, dict) else None
    statuses = synth.get("vk_status") if isinstance(synth, dict) else None
    counts = meta.get("counts") if isinstance(meta, dict) else None
    ann_meta = annotations.get("_meta") if isinstance(annotations, dict) else None
    logical_synth_sha = sha256_file(synth_path)
    if (not isinstance(variants, dict) or not variants
            or not isinstance(meta, dict)
            or meta.get("format") != "rw_synth@3"
            or meta.get("arch") != arch
            or meta.get("schema_sha256") != schema_sha
            or meta.get("narrow_audit") != "pass"
            or not re.fullmatch(r"[0-9a-f]{64}", str(meta.get("rules_sha256") or ""))
            or not isinstance(statuses, dict)
            or set(statuses) != set(variants)
            or not isinstance(counts, dict)):
        raise ViewerError(f"{arch}: R/W evidence identity does not bind the selected schema")

    allowed_statuses = {"probed", "no_witness", "no_clean_key"}
    if any(
        not isinstance(value, list)
        or len(value) != 3
        or value[0] not in allowed_statuses
        or any(type(number) is not int or number < 0 for number in value[1:])
        or (value[0] == "no_witness" and value[1] != 0)
        or (value[0] in {"probed", "no_clean_key"} and value[1] == 0)
        for value in statuses.values()
    ):
        raise ViewerError(f"{arch}: R/W evidence variant status is malformed")

    specs = synth.get("specs")
    key_list = synth.get("key_list")
    vk_keys = synth.get("vk_keys")
    if (
        not isinstance(specs, dict)
        or not specs
        or any(not isinstance(key, str) or not key for key in specs)
        or not isinstance(key_list, list)
        or key_list != sorted(specs)
        or not isinstance(vk_keys, dict)
    ):
        raise ViewerError(f"{arch}: R/W evidence key index is malformed")

    posset_re = re.compile(r"[0-9]+\.[0-9]+(?:,[0-9]+\.[0-9]+)*\Z")
    for key, possets in specs.items():
        if not isinstance(possets, dict) or not possets:
            raise ViewerError(f"{arch}: R/W evidence spec is malformed: {key}")
        for posset, rows in possets.items():
            if not isinstance(posset, str) or not posset_re.fullmatch(posset):
                raise ViewerError(f"{arch}: R/W evidence position set is malformed: {key}")
            expected_positions = {tuple(map(int, value.split("."))) for value in posset.split(",")}
            if (
                not isinstance(rows, list)
                or not rows
                or any(
                    not isinstance(row, list)
                    or len(row) != 5
                    or any(type(number) is not int or number < 0 for number in row)
                    for row in rows
                )
                # a position the rule names may have no observed row
                or not {(row[0], row[1]) for row in rows} <= expected_positions
                or len(rows) != len({(row[0], row[1]) for row in rows})
            ):
                raise ViewerError(f"{arch}: R/W evidence spec rows are malformed: {key}")

    probed_variants = {variant for variant, value in statuses.items() if value[0] == "probed"}
    if set(vk_keys) != probed_variants:
        raise ViewerError(f"{arch}: R/W evidence variant/key map is incomplete")
    for variant, indexes in vk_keys.items():
        if (
            not isinstance(indexes, list)
            or not indexes
            or indexes != sorted(set(indexes))
            or any(
                type(index) is not int or index < 0 or index >= len(key_list)
                for index in indexes
            )
        ):
            raise ViewerError(f"{arch}: R/W evidence variant/key map is malformed: {variant}")

    if not probed_variants or counts.get("keys") != len(specs):
        raise ViewerError(f"{arch}: R/W evidence counts are inconsistent")

    annotation_rows = (
        {key: value for key, value in annotations.items() if key != "_meta"}
        if isinstance(annotations, dict) else {}
    )
    if (
        not isinstance(ann_meta, dict)
        or ann_meta.get("arch") != arch
        or ann_meta.get("schema_sha256") != schema_sha
        or ann_meta.get("synth_sha256") != logical_synth_sha
        or set(annotation_rows) != set(variants)
        or any(not isinstance(value, dict) for value in annotation_rows.values())
    ):
        raise ViewerError(f"{arch}: R/W annotations do not bind the selected evidence")
    return {
        "rw_synth_sha256": logical_synth_sha,
        "rw_annotations_sha256": sha256_file(arch_dir / "rw_annotations.json"),
        "counts": counts,
    }


def http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 20,
) -> tuple[int, dict[str, str], bytes]:
    payload = None
    headers: dict[str, str] = {}
    if body is not None:
        payload = json.dumps(body, separators=(",", ":")).encode()
        headers["Content-Type"] = "application/json"
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, raw
    finally:
        conn.close()
