#!/usr/bin/env python3
"""Build, launch, and smoke-test one isolated multi-architecture ISA viewer.

`bundle` freezes viewer code, tools, schemas and their served sidecars into an immutable bundle;
`deploy` starts it as one systemd user service (Linux) with any packed corpus indexes bound
read-only and a clean environment of its own; `smoke` checks the live endpoint against the bundle.
No mutable path lives in the checkout or the bundle.

  scripts/universal_viewer.py bundle --out DIR --arch sm_100a --arch sm_120a [--schemas DIR]
  scripts/universal_viewer.py deploy --bundle DIR --port 21380 [--corpus-index DIR ...]
  scripts/universal_viewer.py smoke --bundle DIR --port 21380
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

# the siblings sit beside this file; tests load it by path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from universal_viewer_bundle import build_bundle, read_and_verify_bundle  # noqa: E402
from universal_viewer_evidence import (  # noqa: E402
    ViewerError, atomic_json, canonical_arch, http_request, json_load, parse_arch_path,
    repo_root_from_script, sha256_file, unique_map, utc_now, validate_witness)
from universal_viewer_smoke import smoke  # noqa: E402
from rsi_core import nvdisasm as nvd, paths  # noqa: E402


RECEIPT_FORMAT = "cuda-explorer-viewer-deployment-v1"
UNIT_RE = re.compile(r"[A-Za-z0-9_.@-]+\Z")
MEMORY_RE = re.compile(r"[1-9][0-9]*(?:[KMGTPE](?:i?B)?)?\Z", re.I)
# the capabilities an architecture with a bound corpus index must advertise, and one without must not
CORPUS_CAPS = ("corpus_search", "kernel")


def index_arches(index: Path) -> tuple[set[str], dict[str, Any]]:
    """The architectures a packed corpus index (sass-isa/tools/build_corpus_index.py) holds, and its
    meta.json."""
    index = index.expanduser().resolve()
    if not index.is_dir():
        raise ViewerError(f"corpus index is not a directory: {index}")
    for name in ("meta.json", "kernels.jsonl", "search.v3", "aux.v1"):
        if not (index / name).is_file():
            raise ViewerError(f"packed corpus index lacks {name}: {index}")
    meta = json_load(index / "meta.json", "corpus metadata")
    if not isinstance(meta, dict):
        raise ViewerError(f"corpus metadata is not an object: {index}")
    declared = set(meta.get("selected_arches") or ())
    declared.update((meta.get("arch_cubins") or {}).keys())
    arches = {canonical_arch(str(arch)) for arch in declared}
    if not arches:
        raise ViewerError(f"corpus index names no architecture: {index}")
    if int(meta.get("cubins_failed") or 0) != 0:
        raise ViewerError(f"corpus index has failed cubins: {index}")
    if int(meta.get("kernels") or 0) <= 0 or int(meta.get("instructions") or 0) <= 0:
        raise ViewerError(f"corpus index is empty: {index}")
    return arches, meta


def resolve_executable(requested: Path | None, name: str, flag: str) -> Path:
    candidates = [requested.expanduser()] if requested is not None else []
    found = shutil.which(name)
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        path = candidate.resolve()
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise ViewerError(f"cannot find executable {name}; pass {flag}")


def resolve_deployment_inputs(
    args: argparse.Namespace, manifest: dict[str, Any], bundle: Path
) -> tuple[list[Path], dict[str, Path], dict[str, dict[str, Any]], list[Path], dict[str, Path]]:
    """The corpus indexes, each bundled arch's witness file and what it holds, the source indexes,
    and which index owns each indexed arch. Every bundled arch needs an index unless
    --schema-only-arch names it."""
    schema_arches = set(manifest["schema_arches"])
    schema_only = {canonical_arch(arch) for arch in args.schema_only_arch}
    if not schema_only <= schema_arches:
        raise ViewerError(
            "--schema-only-arch must name a bundled architecture: "
            f"{sorted(schema_only - schema_arches)}")
    indexed_expected = schema_arches - schema_only
    indexes = [p.expanduser().resolve() for p in args.corpus_index]
    if len(indexes) != len(set(indexes)):
        raise ViewerError("duplicate --corpus-index path")
    owner: dict[str, Path] = {}
    corpus_ids: set[str] = set()
    for index in indexes:
        if os.pathsep in os.fspath(index):
            raise ViewerError(f"corpus-index path contains {os.pathsep!r}: {index}")
        arches, meta = index_arches(index)
        overlap = arches & owner.keys()
        if overlap:
            arch = sorted(overlap)[0]
            raise ViewerError(f"{arch} occurs in both {owner[arch]} and {index}")
        for arch in arches:
            owner[arch] = index
        corpus = meta.get("corpus")
        if isinstance(corpus, str) and corpus:
            corpus_ids.add(corpus)
    if set(owner) != indexed_expected:
        raise ViewerError(
            "corpus/indexed architecture mismatch: "
            f"missing={sorted(indexed_expected - set(owner))}, "
            f"extra={sorted(set(owner) - indexed_expected)}, "
            f"schema_only={sorted(schema_only)}; pass --corpus-index for each, "
            "or --schema-only-arch for one served without Corpus Search")
    if len(corpus_ids) > 1:
        raise ViewerError("corpus indexes refer to different corpus roots")

    explicit = unique_map(args.witness, "witness")
    unknown = set(explicit) - schema_arches
    if unknown:
        raise ViewerError(f"witnesses name unbundled architectures: {sorted(unknown)}")
    witnesses: dict[str, Path] = {}
    witness_info: dict[str, dict[str, Any]] = {}
    for arch in sorted(schema_arches):
        witnesses[arch] = explicit.get(arch, bundle / "schemas" / arch / "witnesses.json")
        schema_sha = manifest["schemas"][arch]["sha256"]
        witness_info[arch] = validate_witness(witnesses[arch], arch, schema_sha)

    source_indexes = [p.expanduser().resolve() for p in args.source_index]
    if len(source_indexes) != len(set(source_indexes)):
        raise ViewerError("duplicate --source-index path")
    for source in source_indexes:
        if not source.is_dir():
            raise ViewerError(f"source index is not a directory: {source}")
        if os.pathsep in os.fspath(source):
            raise ViewerError(f"source-index path contains {os.pathsep!r}: {source}")
    return indexes, witnesses, witness_info, source_indexes, owner


def port_is_free(host: str, port: int) -> bool:
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((bind_host, port)) != 0


def published_host(host: str) -> str:
    """The address a deployment is reached at, which its readiness check asks and its receipt publishes: the
    address it listens on, or for a viewer listening on every address this computer's outbound IPv4 address (an
    IP address, which the viewer answers whatever its name settings; http://0.0.0.0 reaches nothing, and a
    machine name may be empty or resolve to the reader's own machine), else 127.0.0.1. An empty host is loopback,
    as the viewer binds it (sass-isa/viewer/server/http.py:_resolve_bind)."""
    if not host:
        return "127.0.0.1"
    if host not in ("0.0.0.0", "::"):
        return host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))      # TEST-NET-1: a UDP connect picks the route and sends nothing
            address = sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    return address if address not in ("", "0.0.0.0") else "127.0.0.1"


def published_url(host: str, port: int) -> str:
    """http://<host>:<port>, an IPv6 address in brackets."""
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def systemctl(*args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["systemctl", "--user", *args],
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )


def safe_unit(value: str) -> str:
    unit = value.strip()
    if unit.endswith(".service"):
        unit = unit[:-8]
    if not unit or len(unit) > 180 or not UNIT_RE.fullmatch(unit):
        raise ViewerError(f"invalid systemd unit name: {value!r}")
    return unit


def validate_deployment_ready(
    arch_payload: dict[str, Any],
    corpus_payload: dict[str, Any],
    expected_arches: set[str],
    expected_index_count: int,
    expected_instructions: int,
    indexed_arches: set[str] | None = None,
) -> None:
    """Fail closed unless the runtime exposes the declared federation; arches
    outside ``indexed_arches`` must advertise no corpus capability."""
    if indexed_arches is None:
        indexed_arches = set(expected_arches)
    if not indexed_arches <= expected_arches:
        raise ViewerError("indexed architectures are not advertised")
    entries = arch_payload.get("archs")
    if (
        arch_payload.get("ok") is not True
        or arch_payload.get("corpus_warming") is not False
        or not isinstance(entries, list)
    ):
        raise ViewerError(f"viewer architecture manifest is not terminal: {arch_payload}")
    by_arch = {
        entry.get("arch"): entry
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("arch"), str)
    }
    if set(by_arch) != expected_arches:
        raise ViewerError(
            "viewer architecture inventory mismatch after warm-up: "
            f"got={sorted(by_arch)}, expected={sorted(expected_arches)}")
    required = CORPUS_CAPS
    missing = {}
    overclaimed = {}
    for arch, entry in by_arch.items():
        capabilities = entry.get("capabilities")
        if not isinstance(capabilities, dict):
            capabilities = {}
        if arch in indexed_arches:
            names = [name for name in required if capabilities.get(name) is not True]
            if names:
                missing[arch] = names
        else:
            names = [name for name in required if capabilities.get(name) is True]
            if names:
                overclaimed[arch] = names
    if missing:
        raise ViewerError(f"viewer cold runtime lacks required corpus capabilities: {missing}")
    if overclaimed:
        raise ViewerError(
            "viewer schema-only architectures overclaim corpus capabilities: "
            f"{overclaimed}")

    if expected_index_count == 0:
        if indexed_arches or expected_instructions != 0:
            raise ViewerError("zero-index readiness expectations are inconsistent")
        if corpus_payload.get("warming") is True:
            raise ViewerError("zero-index corpus backend is still warming")
        return

    meta = corpus_payload.get("meta")
    if corpus_payload.get("ok") is not True or not isinstance(meta, dict):
        raise ViewerError(f"viewer corpus metadata is unavailable: {corpus_payload}")
    try:
        selected = set(meta.get("selected_arches") or ())
        observed_count = int(meta.get("index_count") or 0)
        observed_instructions = int(meta.get("instructions") or 0)
    except (TypeError, ValueError) as exc:
        raise ViewerError(f"viewer corpus metadata is malformed: {meta}") from exc
    expected_federated = expected_index_count > 1
    if (
        selected != indexed_arches
        or observed_count != expected_index_count
        or observed_instructions != expected_instructions
        or bool(meta.get("federated")) != expected_federated
    ):
        raise ViewerError(
            "viewer corpus federation identity mismatch after warm-up: "
            f"selected={sorted(selected)}, index_count={observed_count}, "
            f"instructions={observed_instructions}, "
            f"federated={bool(meta.get('federated'))}; expected "
            f"selected={sorted(indexed_arches)}, "
            f"index_count={expected_index_count}, "
            f"instructions={expected_instructions}, "
            f"federated={expected_federated}")


def wait_for_terminal_arch_manifest(
    host: str,
    port: int,
    deadline: float,
    unit: str,
) -> dict[str, Any]:
    """Poll the nonblocking manifest until the cold warm is terminal."""
    last_error = ""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ViewerError(
                "viewer corpus did not finish warming within the readiness "
                f"budget: {last_error or 'still warming'}")
        try:
            status, _headers, raw = http_request(
                host,
                port,
                "GET",
                "/api/archs",
                timeout=min(5.0, remaining),
            )
            payload = json.loads(raw) if raw else {}
        except (OSError, http.client.HTTPException) as exc:
            last_error = str(exc)
            payload = None
        except json.JSONDecodeError as exc:
            raise ViewerError("viewer architecture manifest returned malformed JSON") from exc

        if payload is not None:
            if status != 200 or not isinstance(payload, dict):
                raise ViewerError(
                    f"viewer architecture manifest returned HTTP {status}: "
                    f"{payload}")
            if payload.get("ok") is not True:
                raise ViewerError(f"viewer architecture manifest is not OK: {payload}")
            warming = payload.get("corpus_warming")
            if warming is False:
                return payload
            if warming is not True:
                raise ViewerError(
                    "viewer architecture manifest has invalid warming state: "
                    f"{payload}")
            last_error = "corpus_warming=true"

        proc = systemctl("is-active", f"{unit}.service")
        if proc.returncode != 0 and proc.stdout.strip() not in ("activating", "reloading"):
            raise ViewerError(
                f"{unit}.service exited while corpus was warming: "
                f"{proc.stdout.strip()} {proc.stderr.strip()}")
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))


def deploy(args: argparse.Namespace) -> dict[str, Any]:
    bundle = args.bundle.expanduser().resolve()
    manifest = read_and_verify_bundle(bundle)
    indexes, witnesses, witness_info, source_indexes, owners = resolve_deployment_inputs(
        args, manifest, bundle)
    primary = manifest["primary_arch"]
    arches = manifest["schema_arches"]
    indexed_arches = set(owners)
    schema_only_arches = set(arches) - indexed_arches
    index_metas = [json_load(index / "meta.json", "corpus metadata") for index in indexes]
    expected_instructions = sum(int(meta.get("instructions") or 0) for meta in index_metas)

    if not 1024 <= args.port <= 65535:
        raise ViewerError("port must be between 1024 and 65535")
    if not math.isfinite(args.ready_timeout) or args.ready_timeout <= 0:
        raise ViewerError("--ready-timeout must be finite and positive")
    if not MEMORY_RE.fullmatch(args.memory_max):
        raise ViewerError(f"invalid --memory-max value {args.memory_max!r}")
    unit = safe_unit(args.unit or f"cuda-explorer-viewer-{manifest['bundle_id'][:12]}")
    state = (
        args.state_dir.expanduser().resolve()
        if args.state_dir
        else bundle.with_name(f"{bundle.name}-runtime")
    )
    if state == bundle or bundle in state.parents:
        raise ViewerError("--state-dir must be outside the immutable bundle")
    marker = state / ".viewer-owner.json"
    owner_claim = {
        "format": "cuda-explorer-viewer-state-owner-v1",
        "bundle_id": manifest["bundle_id"],
        "unit": f"{unit}.service",
    }
    if marker.is_file():
        if json_load(marker, "viewer state owner") != owner_claim:
            raise ViewerError(f"state directory belongs to another deployment: {state}")
    elif state.exists() and any(state.iterdir()):
        raise ViewerError(f"nonempty state directory has no ownership marker: {state}")
    else:
        state.mkdir(parents=True, exist_ok=True)
        atomic_json(marker, owner_claim, mode=0o400)
        marker.chmod(0o400)

    active_before_preflight = systemctl("is-active", f"{unit}.service")
    if active_before_preflight.returncode == 0:
        if not args.replace:
            raise ViewerError(
                f"{unit}.service is already active; choose another --unit "
                "or pass --replace")
    elif not port_is_free(args.host, args.port):
        raise ViewerError(f"{args.host}:{args.port} is already in use")

    for path in (
        state,
        state / "home",
        state / "tmp",
        state / "cache",
        state / "cache" / "pycache",
        state / "cache" / "xdg",
        state / "cache" / "cuda",
        state / "cache" / "nvdisasm",
        state / "witnesses",
        state / "logs",
        state / "receipts",
    ):
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o700)

    corpus_bin = (resolve_executable(args.corpus_index_bin, "corpus-index", "--corpus-index-bin")
                  if indexes else None)
    sass_bin = resolve_executable(args.sass_serve_bin, "sass", "--sass-serve-bin")
    python = (args.python.expanduser().resolve() if args.python else Path(sys.executable).resolve())
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ViewerError(f"Python executable is unavailable: {python}")
    # the nvdisasm every call runs (rsi_core.nvdisasm), or the one --nvdisasm names
    try:
        nv = nvd.identity(args.nvdisasm.expanduser() if args.nvdisasm else None)
    except nvd.Unavailable as e:
        raise ViewerError(f"nvdisasm executable is unavailable: {e}") from None
    nvdisasm = Path(nv.path).resolve()
    # a certified default is one this nvdisasm's bytes printed as the schema does
    for arch, info in witness_info.items():
        if info["certified_defaults"] and info["nvdisasm_sha256"] != nv.sha256:
            raise ViewerError(
                f"{arch} witness defaults were certified by other nvdisasm bytes "
                f"({info['nvdisasm_sha256'][:12]}, here {nv.sha256[:12]}); pass the CUDA 13.5 "
                "nvdisasm with --nvdisasm")

    sched_data = (args.sched_data.expanduser().resolve() if args.sched_data else None)
    if sched_data is not None and not sched_data.is_dir():
        raise ViewerError(f"--sched-data directory is absent: {sched_data}")

    # a witness file from outside the bundle is frozen into the state folder, so it cannot change
    # under the running service
    for arch, source in sorted(witnesses.items()):
        if bundle in source.parents:
            continue
        source_sha = sha256_file(source)
        frozen = state / "witnesses" / f"{arch}-{source_sha[:16]}.json"
        if frozen.exists() and sha256_file(frozen) != source_sha:
            raise ViewerError(f"witness snapshot collision: {frozen}")
        if not frozen.exists():
            shutil.copy2(source, frozen)
            frozen.chmod(0o400)
        witness_info[arch].update(source_path=os.fspath(source), path=os.fspath(frozen))
        witnesses[arch] = frozen

    schema_map = {arch: os.fspath(bundle / "schemas" / arch / "schema.json") for arch in arches}
    env = {
        "PATH": f"{python.parent}:{nvdisasm.parent}:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "HOME": os.fspath(state / "home"),
        "TMPDIR": os.fspath(state / "tmp"),
        "TMP": os.fspath(state / "tmp"),
        "TEMP": os.fspath(state / "tmp"),
        "XDG_CACHE_HOME": os.fspath(state / "cache" / "xdg"),
        "PYTHONPYCACHEPREFIX": os.fspath(state / "cache" / "pycache"),
        "CUDA_CACHE_PATH": os.fspath(state / "cache" / "cuda"),
        "NVDISASM_CACHE_DIR": os.fspath(state / "cache" / "nvdisasm"),
        "NVDISASM_CACHE_DB": os.fspath(state / "cache" / "nvdisasm" / "cache.sqlite3"),
        "PYTHONHASHSEED": "0",
        "PYTHONUNBUFFERED": "1",
        "VIEWER_HOST": args.host,
        "VIEWER_PORT": str(args.port),
        "VIEWER_ARCH": primary,
        "VIEWER_NVDISASM_ARCH": primary.replace("sm_", "SM", 1),
        "VIEWER_SCHEMAS_DIR": os.fspath(bundle / "schemas"),
        # sort-ok: arch -> path map, not a schema body; stable env var wanted
        "VIEWER_SCHEMA_MAP": json.dumps(schema_map, sort_keys=True, separators=(",", ":")),
        "VIEWER_WITNESSES_MAP": json.dumps(
            {arch: os.fspath(path) for arch, path in sorted(witnesses.items())},
            sort_keys=True,
            separators=(",", ":"),
        ),
        "SASS_ISA_SCHEMA": os.fspath(bundle / "schema.json"),
        "VIEWER_PACKED_START_TIMEOUT": str(args.ready_timeout),
        "NVDISASM": os.fspath(nvdisasm),
    }
    if args.no_packed_point_helper:
        # a point-query helper duplicates each member's resident index (about 2x RSS)
        env["VIEWER_PACKED_POINT_HELPER"] = "0"
    if indexes:
        env["CORPUS_INDEXES"] = os.pathsep.join(map(os.fspath, indexes))
        env["CORPUS_INDEX_BIN"] = os.fspath(corpus_bin)
        env["PATH"] = f"{corpus_bin.parent}:{env['PATH']}"
    else:
        env["VIEWER_CORPUS_EXPECTED"] = "0"
    if source_indexes:
        env["SRC_CORPUS_INDEXES"] = os.pathsep.join(map(os.fspath, source_indexes))
    env.update(paths.sass_bin_env(sass_bin))     # every engine name, so no alias disagrees
    if sched_data is not None:
        env["SASS_SCHED_DATA"] = os.fspath(sched_data)
    # the names besides IP addresses and loopback the viewer answers (a short or LAN name of this computer, a DNS
    # name, a reverse proxy that passes on the browser's Host), which it otherwise refuses with 421
    allowed_hosts = os.environ.get("KSCOPE_ALLOWED_HOSTS", "")
    if allowed_hosts.strip():
        env["KSCOPE_ALLOWED_HOSTS"] = allowed_hosts

    log = state / "logs" / f"{unit}.log"
    log.touch(exist_ok=True)

    # the old deployment keeps serving until every preflight has passed
    if active_before_preflight.returncode == 0:
        systemctl("stop", f"{unit}.service", check=True)
    if not port_is_free(args.host, args.port):
        raise ViewerError(f"{args.host}:{args.port} is already in use")

    command = [
        "systemd-run",
        "--user",
        f"--unit={unit}",
        "--collect",
        "--service-type=exec",
        "--quiet",
        f"--property=WorkingDirectory={bundle}",
        "--property=OOMScoreAdjust=800",
        f"--property=MemoryMax={args.memory_max}",
        "--property=MemorySwapMax=0",
        "--property=TasksMax=4096",
        "--property=KillSignal=SIGINT",
        "--property=TimeoutStopSec=30",
        "--property=Restart=on-failure",
        "--property=RestartSec=2",
        "--property=UMask=0077",
        f"--property=StandardOutput=append:{log}",
        f"--property=StandardError=append:{log}",
        "/usr/bin/env",
        "-i",
        *[f"{key}={value}" for key, value in sorted(env.items())],
        os.fspath(python),
        os.fspath(bundle / "viewer" / "serve.py"),
    ]
    try:
        subprocess.run(command, check=True, timeout=30)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ViewerError(f"systemd viewer launch failed: {exc}") from exc

    start_utc = utc_now()

    def fail_started(message: str, cause: BaseException | None = None) -> None:
        stopped = systemctl("stop", f"{unit}.service")
        suffix = ""
        if stopped.returncode != 0:
            suffix = (
                f"; additionally failed to stop {unit}.service: "
                f"{stopped.stdout.strip()} {stopped.stderr.strip()}")
        error = ViewerError(message + suffix)
        if cause is not None:
            raise error from cause
        raise error

    def log_tail() -> str:
        try:
            return log.read_text(errors="replace")[-8000:]
        except OSError:
            return ""

    # the address the receipt publishes, which readiness asks too, so a published URL is one that answered
    ready_host = published_host(args.host)
    if not args.no_wait:
        deadline = time.monotonic() + args.ready_timeout
        last_error = ""
        # readiness is corpus_warming=false from /api/archs, never inferred from schema names
        while time.monotonic() < deadline:
            try:
                status, _headers, raw = http_request(
                    ready_host, args.port, "GET", "/index.html", timeout=2)
                if status == 200 and raw:
                    break
                last_error = f"static HTTP {status}"
            except (OSError, http.client.HTTPException) as exc:
                last_error = str(exc)
            proc = systemctl("is-active", f"{unit}.service")
            if proc.returncode != 0 and proc.stdout.strip() not in ("activating", "reloading"):
                fail_started(
                    f"{unit}.service exited during startup: "
                    f"{proc.stdout.strip()} {proc.stderr.strip()}\n{log_tail()}")
            time.sleep(0.25)
        else:
            fail_started(
                f"viewer did not become ready in {args.ready_timeout}s: "
                f"{last_error}; see {log}")

        try:
            payload = wait_for_terminal_arch_manifest(ready_host, args.port, deadline, unit)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ViewerError(
                    "viewer exhausted readiness budget before corpus identity validation")
            meta_status, _meta_headers, meta_raw = http_request(
                ready_host, args.port, "GET", "/api/corpus_meta", timeout=remaining)
            corpus_payload = json.loads(meta_raw) if meta_raw else {}
            if meta_status != 200:
                raise ViewerError(
                    f"viewer corpus metadata returned HTTP {meta_status}: "
                    f"{corpus_payload}")
            validate_deployment_ready(
                payload,
                corpus_payload,
                set(arches),
                len(indexes),
                expected_instructions,
                indexed_arches,
            )
        except (OSError, http.client.HTTPException, json.JSONDecodeError, ViewerError) as exc:
            proc = systemctl("is-active", f"{unit}.service")
            fail_started(
                f"viewer corpus warm-up failed within {args.ready_timeout}s "
                f"(service={proc.stdout.strip() or 'unknown'}): {exc}; "
                f"see {log}\n{log_tail()}", exc)

    receipt = {
        "format": RECEIPT_FORMAT,
        "started_utc": start_utc,
        "unit": f"{unit}.service",
        "url": published_url(ready_host, args.port),
        "host": args.host,
        "port": args.port,
        "bundle": os.fspath(bundle),
        "bundle_id": manifest["bundle_id"],
        "primary_arch": primary,
        "schema_arches": arches,
        "indexed_arches": sorted(indexed_arches),
        "schema_only_arches": sorted(schema_only_arches),
        "corpus_indexes": list(map(os.fspath, indexes)),
        "witnesses": witness_info,
        "source_indexes": list(map(os.fspath, source_indexes)),
        "sched_data": os.fspath(sched_data) if sched_data else None,
        "nvdisasm": {"path": os.fspath(nvdisasm), "version": nv.version, "sha256": nv.sha256},
        "state_dir": os.fspath(state),
        "log": os.fspath(log),
        "memory_max": args.memory_max,
        "packed_point_helper": not args.no_packed_point_helper,
    }
    receipt_path = state / "receipts" / f"{unit}.json"
    atomic_json(receipt_path, receipt)
    receipt["receipt"] = os.fspath(receipt_path)
    print(json.dumps({"ok": True, **receipt}, sort_keys=True))
    return receipt


def add_bundle_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--repo",
        type=Path,
        default=repo_root_from_script(),
        help="repository root whose viewer and tools are frozen (default: this checkout)",
    )
    parser.add_argument("--out", type=Path, required=True, help="new immutable bundle directory")
    parser.add_argument(
        "--arch", action="append", default=[], required=True,
        help="architecture to bundle (repeatable)",
    )
    parser.add_argument(
        "--schemas", type=Path,
        help="schema tree holding <arch>/schema.json and its served sidecars "
             "(default: the repository's sass-isa/schemas)",
    )
    parser.add_argument(
        "--cohort-artifact", type=Path, action="append", default=[],
        help="xarch_verdicts.json, xarch_adjudication.json or modifier_xarch_evidence.json to "
             "bundle; it must bind exactly the bundled schemas (repeatable; one in the schema "
             "tree that does is bundled without this)",
    )
    parser.add_argument(
        "--primary",
        help="architecture selected when the viewer opens (default: the oldest)",
    )


def add_deploy_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bundle", type=Path, required=True,
        help="immutable directory produced by the bundle command",
    )
    parser.add_argument(
        "--state-dir", type=Path,
        help="mutable runtime state (default: sibling of the bundle)",
    )
    parser.add_argument("--port", type=int, required=True, help="HTTP listen port")
    parser.add_argument("--host", default="127.0.0.1", help="listen host")
    parser.add_argument("--unit", help="systemd user-unit name")
    parser.add_argument(
        "--replace", action="store_true",
        help="replace an existing deployment using the same unit/state",
    )
    parser.add_argument(
        "--schema-only-arch",
        action="append",
        default=[],
        help="bundled architecture to serve without a corpus index (repeatable)",
    )
    parser.add_argument(
        "--corpus-index", type=Path, action="append", default=[],
        help="packed corpus-index directory (repeatable)",
    )
    parser.add_argument(
        "--source-index", type=Path, action="append", default=[],
        help="optional source-index member (repeatable)",
    )
    parser.add_argument(
        "--witness", type=parse_arch_path, action="append", default=[],
        metavar="ARCH=PATH",
        help="witness file to use instead of the bundled one (repeatable)",
    )
    parser.add_argument("--corpus-index-bin", type=Path)
    parser.add_argument("--sass-serve-bin", type=Path)
    parser.add_argument("--nvdisasm", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument(
        "--sched-data",
        type=Path,
        help="read-only sass_sched artifact directory; the viewer's R/W "
             "dependency filter reads its learned register widths (optional)",
    )
    parser.add_argument("--memory-max", default="64G")
    parser.add_argument(
        "--no-packed-point-helper",
        action="store_true",
        help="share the primary packed-index channel for point lookups instead "
             "of duplicating every member's resident index",
    )
    parser.add_argument(
        "--ready-timeout",
        type=float,
        default=600,
        help="seconds allowed for static startup plus one cold corpus warm-up "
             "(default: 600)",
    )
    parser.add_argument("--no-wait", action="store_true")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Build, deploy, and verify an isolated multi-architecture ISA viewer.",
        epilog="Typical flow:\n"
               "  universal_viewer.py bundle --out BUNDLE --arch sm_120a\n"
               "  universal_viewer.py deploy --bundle BUNDLE --port 8765 --schema-only-arch sm_120a\n"
               "  universal_viewer.py smoke --bundle BUNDLE --port 8765 --schema-only-arch sm_120a\n\n"
               "Run '<command> --help' for command-specific options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = root.add_subparsers(
        dest="command", required=True, title="commands", metavar="COMMAND")
    bundle_cmd = commands.add_parser(
        "bundle",
        help="freeze schemas and viewer assets into an immutable bundle",
        description="Freeze selected schemas, their served sidecars, and the viewer code.",
    )
    add_bundle_args(bundle_cmd)
    bundle_cmd.set_defaults(func=build_bundle)

    deploy_cmd = commands.add_parser(
        "deploy",
        help="launch the bundle as one systemd user service (Linux)",
        description="Launch an immutable bundle with isolated mutable state.",
    )
    add_deploy_args(deploy_cmd)
    deploy_cmd.set_defaults(func=deploy)

    smoke_cmd = commands.add_parser(
        "smoke",
        help="exercise every advertised architecture and capability",
        description="Verify the live viewer, its schemas, and bound indexes.",
    )
    smoke_cmd.add_argument("--bundle", type=Path)
    smoke_cmd.add_argument("--arch", action="append", default=[])
    smoke_cmd.add_argument("--schema-only-arch", action="append", default=[])
    smoke_cmd.add_argument("--host", default="127.0.0.1")
    smoke_cmd.add_argument("--port", type=int, required=True)
    smoke_cmd.add_argument("--timeout", type=float, default=20)
    smoke_cmd.add_argument("--out", type=Path)
    smoke_cmd.set_defaults(func=smoke)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        args.func(args)
    except ViewerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
