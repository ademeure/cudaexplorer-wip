"""Smoke-check a deployed universal viewer against its bundle."""

from __future__ import annotations

import argparse
import json
import re
from typing import Any
from urllib.parse import urlencode

from universal_viewer_bundle import read_and_verify_bundle
from universal_viewer_evidence import (
    WITNESS_CONTRACT, ViewerError, atomic_json, canonical_arch, http_request, utc_now)


SMOKE_FORMAT = "cuda-explorer-viewer-smoke-v1"
# what every bundled architecture must offer, and what one with a corpus index adds
SCHEMA_CAPS = {"schema", "browse", "decode", "assemble", "disasm", "isa_search", "pipes", "witnesses"}
CORPUS_CAPS = {"corpus_search", "kernel"}


def json_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 20,
) -> dict[str, Any]:
    status, _headers, raw = http_request(host, port, method, path, body=body, timeout=timeout)
    try:
        payload = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ViewerError(f"{method} {path} returned non-JSON HTTP {status}") from exc
    if status != 200:
        raise ViewerError(f"{method} {path} returned HTTP {status}: {payload}")
    if not isinstance(payload, dict):
        raise ViewerError(f"{method} {path} did not return an object")
    return payload


def normalize_sass(text: str) -> str:
    # the decode API keeps the trailing ';', the oracle endpoint does not
    return re.sub(r";?\s*$", "", re.sub(r"\s+", " ", text.strip())).upper()


def probe_cohort_artifacts(manifest: dict[str, Any] | None, host: str, port: int, timeout: float,
                           require: Any) -> None:
    """Each cross-architecture file the bundle admitted is served, bound to the served schemas, with
    the rows and verified claims the bundle counted."""
    for name, admitted in sorted(((manifest or {}).get("cohort_artifacts") or {}).items()):
        route = "/api/" + name.removesuffix(".json")
        served = json_request(host, port, "GET", route, timeout=timeout)
        meta = served.get("_meta") or {}
        rows = served.get("mnemonics")
        claims = served.get("claims")
        require(
            served.get("available") is True
            and meta.get("schema_sha256") == admitted["schema_sha256"]
            and ("mnemonics" not in admitted
                 or (isinstance(rows, dict) and len(rows) == admitted["mnemonics"]))
            and ("verified" not in admitted
                 or (isinstance(claims, list) and len(claims) == admitted["claims"]
                     and sum(isinstance(c, dict) and c.get("status") == "verified" for c in claims)
                     == admitted["verified"])),
            f"{route} serves the admitted {name}",
            {"available": served.get("available"), "error": served.get("error"),
             "mnemonics": len(rows) if isinstance(rows, dict) else None,
             "claims": len(claims) if isinstance(claims, list) else None},
        )


def smoke(args: argparse.Namespace) -> dict[str, Any]:
    manifest = read_and_verify_bundle(args.bundle) if args.bundle else None
    if manifest:
        expected = set(manifest["schema_arches"])
    else:
        expected = {canonical_arch(arch) for arch in args.arch}
    if not expected:
        raise ViewerError("smoke needs a bundle or at least one --arch")
    schema_only_arches = {canonical_arch(arch) for arch in args.schema_only_arch}
    if not schema_only_arches <= expected:
        raise ViewerError("--schema-only-arch must name an advertised architecture")
    indexed_arches = expected - schema_only_arches

    host, port = args.host, args.port
    checks: list[dict[str, Any]] = []

    def require(condition: Any, name: str, detail: Any = "") -> None:
        ok = bool(condition)
        checks.append({"check": name, "ok": ok, "detail": str(detail)[:2000]})
        if not ok:
            raise ViewerError(f"smoke failed: {name}: {detail}")

    for path, label in (("/", "static index"), ("/app.js", "static application")):
        status, _headers, body = http_request(host, port, "GET", path, timeout=args.timeout)
        require(status == 200 and body, label)

    arch_payload = json_request(host, port, "GET", "/api/archs", timeout=args.timeout)
    entries = {
        entry.get("arch"): entry
        for entry in arch_payload.get("archs", [])
        if isinstance(entry, dict) and entry.get("arch")
    }
    require(
        arch_payload.get("ok") is True and set(entries) == expected,
        "exact advertised architecture inventory",
        arch_payload,
    )
    primary = arch_payload.get("current")
    require(
        primary in expected
        and entries[primary].get("primary") is True
        and sum(bool(entry.get("primary")) for entry in entries.values()) == 1,
        "one primary architecture",
        primary,
    )

    probe_cohort_artifacts(manifest, host, port, args.timeout, require)

    per_arch: dict[str, Any] = {}
    for arch in sorted(expected):
        entry = entries[arch]
        capabilities = entry.get("capabilities") or {}
        assets = entry.get("assets") or {}
        required = SCHEMA_CAPS | (CORPUS_CAPS if arch in indexed_arches else set())
        missing = sorted(name for name in required if capabilities.get(name) is not True)
        require(not missing, f"{arch} capabilities", missing)
        if arch in schema_only_arches:
            require(
                all(capabilities.get(name) is not True for name in CORPUS_CAPS),
                f"{arch} schema-only corpus capabilities absent",
                capabilities,
            )
        record: dict[str, Any] = {"capabilities": capabilities}

        if manifest:
            defaults = json_request(
                host, port, "GET",
                f"/api/witness_defaults?{urlencode({'arch': arch})}",
                timeout=args.timeout,
            )
            witness = manifest["schemas"][arch]["witnesses"]
            if witness["certified_defaults"]:
                require(
                    defaults.get("ok") is True
                    and defaults.get("arch") == arch
                    and defaults.get("contract") == WITNESS_CONTRACT
                    and defaults.get("count") == witness["defaults"]
                    and isinstance(defaults.get("defaults"), dict),
                    f"{arch} certified default inventory",
                    {"count": defaults.get("count"), "expected": witness["defaults"],
                     "contract": defaults.get("contract")},
                )

        schema_url = assets.get("schema") or entry.get("schema_url")
        require(bool(schema_url), f"{arch} schema URL")
        schema = json_request(host, port, "GET", schema_url, timeout=args.timeout)
        variants = schema.get("variants")
        require(
            schema.get("arch") == arch
            and schema.get("instr_width_bits") == 128
            and isinstance(variants, dict)
            and bool(variants),
            f"{arch} schema identity",
        )
        if manifest:
            require(
                entry.get("schema_sha256") == manifest["schemas"][arch]["sha256"],
                f"{arch} served schema is the bundled one",
                entry.get("schema_sha256"),
            )
        base = next(
            (
                str(value.get("base_name"))
                for _vk, value in sorted(variants.items())
                if isinstance(value, dict) and value.get("base_name")
            ),
            None,
        )
        require(base, f"{arch} schema mnemonic")
        isa = json_request(
            host, port, "GET",
            f"/api/isa_search?{urlencode({'q': base, 'arch': arch})}",
            timeout=args.timeout,
        )
        require(
            isa.get("ok") is True and int(isa.get("total_variants") or 0) > 0,
            f"{arch} ISA search",
            isa,
        )

        # one sample line that assembles, decodes back, and prints as nvdisasm prints it
        closure = None
        errors: list[str] = []
        for vk, variant in sorted(variants.items()):
            sample = variant.get("sample_disasm") if isinstance(variant, dict) else None
            if not isinstance(sample, str) or not sample.strip():
                continue
            assembled = json_request(
                host, port, "POST", "/api/assemble",
                body={"arch": arch, "sass": sample}, timeout=args.timeout)
            if not assembled.get("ok") or not assembled.get("ic_hex"):
                errors.append(f"{vk}: assemble")
            else:
                decoded = json_request(
                    host, port, "POST", "/api/decode",
                    body={"arch": arch, "hex": assembled["ic_hex"], "lossless": True},
                    timeout=args.timeout,
                )
                disasm = json_request(
                    host, port, "POST", "/api/disasm",
                    body={"arch": arch, "hex": assembled["ic_hex"]},
                    timeout=args.timeout,
                )
                if (
                    decoded.get("ok")
                    and decoded.get("matched")
                    and decoded.get("sass")
                    and disasm.get("ok")
                    and disasm.get("sass")
                    and normalize_sass(decoded["sass"]) == normalize_sass(disasm["sass"])
                ):
                    closure = {"variant": assembled.get("vk"), "ic_hex": assembled["ic_hex"]}
                    break
                errors.append(f"{vk}: decode/oracle mismatch")
            if len(errors) >= 64:
                break
        require(closure is not None, f"{arch} assemble/decode/disasm closure", errors)
        record.update({"variants": len(variants), "closure": closure})

        for feature, key in (("pipes", "pipes"), ("descriptions", "descriptions"),
                             ("PTX correlation", "ptx_correlation")):
            url = assets.get(key)
            require(bool(url), f"{arch} {feature} URL")
            status, _headers, raw = http_request(host, port, "GET", url, timeout=args.timeout)
            require(status == 200 and raw, f"{arch} {feature} asset", status)

        if arch in schema_only_arches:
            record["corpus"] = "schema-only; index not bound"
            per_arch[arch] = record
            continue

        corpus = json_request(
            host, port, "GET",
            f"/api/corpus_meta?{urlencode({'arch': arch})}",
            timeout=args.timeout,
        )
        meta = corpus.get("meta") or {}
        require(
            corpus.get("ok") is True
            and int(meta.get("cubins_failed") or 0) == 0
            and int(meta.get("kernels") or 0) > 0
            and int(meta.get("instructions") or 0) > 0,
            f"{arch} corpus metadata",
            corpus,
        )
        search = None
        for query in ("EXIT", "MOV", "S2R", "."):
            candidate = json_request(
                host, port, "GET",
                f"/api/search?{urlencode({'q': query, 'arch': arch, 'limit': 1, 'examples': 1})}",
                timeout=max(args.timeout, 60),
            )
            if (
                candidate.get("ok") is True
                and int(candidate.get("total_matches") or 0) > 0
                and candidate.get("results")
            ):
                search = candidate
                break
        require(search is not None, f"{arch} selected-architecture corpus search")
        kernel_id = search["results"][0].get("id")
        kernel = json_request(
            host, port, "GET",
            f"/api/kernel?{urlencode({'id': kernel_id})}",
            timeout=max(args.timeout, 60),
        )
        require(
            kernel.get("ok") is True and kernel.get("arch") == arch and bool(kernel.get("sass")),
            f"{arch} kernel expansion",
            kernel,
        )
        record.update({"search_matches": search.get("total_matches"), "kernel": kernel_id})
        per_arch[arch] = record

    global_search: dict[str, Any] | None = None
    if indexed_arches:
        # all-architecture scope; a schema-only architecture has no corpus to query
        global_meta = json_request(host, port, "GET", "/api/corpus_meta", timeout=args.timeout)
        selected = set((global_meta.get("meta") or {}).get("selected_arches") or ())
        require(
            global_meta.get("ok") is True and selected == indexed_arches,
            "all-architecture corpus scope",
            global_meta,
        )
        global_search = json_request(
            host, port, "GET",
            f"/api/search?{urlencode({'q': 'EXIT', 'limit': 3, 'examples': 1})}",
            timeout=max(args.timeout, 60),
        )
        require(
            global_search.get("ok") is True
            and int(global_search.get("total_matches") or 0) > 0
            and bool(global_search.get("results")),
            "all-architecture corpus search",
            global_search,
        )

    result = {
        "format": SMOKE_FORMAT,
        "completed_utc": utc_now(),
        "ok": True,
        "url": f"http://{host}:{port}",
        "primary_arch": primary,
        "advertised_arches": sorted(expected),
        "indexed_arches": sorted(indexed_arches),
        "schema_only_arches": sorted(schema_only_arches),
        "bundle_id": manifest.get("bundle_id") if manifest else None,
        "per_arch": per_arch,
        "all_search_matches": (global_search.get("total_matches") if global_search else None),
        "checks": checks,
    }
    if args.out:
        atomic_json(args.out.expanduser().resolve(), result)
    print(json.dumps(result, sort_keys=True))
    return result
