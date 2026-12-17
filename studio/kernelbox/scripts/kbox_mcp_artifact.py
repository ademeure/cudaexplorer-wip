#!/usr/bin/env python3
"""List, read and export MCP-owned KernelBox debug and review artifacts. ``export`` is the human
side of a review handoff: it writes the embedded or source report as a file Nsight Compute
opens, plus the SASS, the LLM's analysis and a manifest."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from _kbox_mcp import (
    require_mcp_url,
    _MCPClient,
    _extract_mcp_payload,
    _mcp_token_from_env,
)


async def _call(args, tool: str, payload: dict) -> dict:
    token = args.mcp_token or _mcp_token_from_env()
    if not token:
        raise SystemExit("Missing MCP token")
    payload = dict(payload)
    if tool == "artifact_read":
        payload.setdefault("client_sent_ts", time.time())
    async with _MCPClient(
            require_mcp_url(args.mcp_url),
            token,
            open_timeout_s=args.mcp_open_timeout_s,
            progress_interval_s=args.mcp_progress_interval_s,
    ) as client:
        raw, call_timings = await client.call_tool(
            tool,
            payload,
            timeout_s=args.mcp_call_timeout_s,
            progress_interval_s=args.mcp_progress_interval_s,
            label=tool,
        )
        data = _extract_mcp_payload(raw)
        if isinstance(data, dict):
            data["_client_timings"] = {
                "session_open": dict(client.timings),
                "call_tool": call_timings,
            }
        return data


def _cmd_list(args) -> None:
    payload = {
        "limit": args.limit,
        "include_all": args.include_all,
    }
    if args.kind:
        payload["kind"] = args.kind
    data = asyncio.run(_call(args, "artifact_list", payload))
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return
    print(f"enabled={data.get('enabled')} count={data.get('count')}")
    for item in data.get("artifacts", []):
        print(
            f"{item.get('id')} {item.get('kind')} "
            f"{item.get('label')} owner={item.get('owner')} "
            f"bytes={item.get('size_bytes')} created={item.get('created_iso')}"
        )


def _cmd_read(args) -> None:
    decode_json = args.decode_json and not args.timings_only
    data = asyncio.run(_call(
        args,
        "artifact_read",
        {
            "artifact_id": args.artifact_id,
            "offset": args.offset,
            "max_bytes": args.max_bytes,
            "decode_json": decode_json,
        },
    ))
    if args.timings_only:
        slim = {
            "artifact_id": args.artifact_id,
            "bytes": data.get("bytes"),
            "total_bytes": data.get("total_bytes"),
            "eof": data.get("eof"),
            "metadata": data.get("metadata"),
            "server_timings": data.get("server_timings"),
            "_client_timings": data.get("_client_timings"),
        }
        print(json.dumps(slim, indent=2, sort_keys=True))
        return
    if args.output:
        Path(args.output).write_text(data.get("content", ""))
        print(f"wrote {data.get('bytes')} bytes to {args.output}")
        return
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        print(data.get("content", ""))


async def _read_full_artifact_json(args, artifact_id: str) -> dict:
    offset = 0
    chunks: list[str] = []
    total_bytes = None
    while True:
        data = await _call(
            args,
            "artifact_read",
            {
                "artifact_id": artifact_id,
                "offset": offset,
                "max_bytes": args.max_bytes,
                "decode_json": False,
            },
        )
        if total_bytes is None:
            total_bytes = data.get("total_bytes")
        chunk = data.get("content", "")
        if not isinstance(chunk, str):
            raise SystemExit("artifact_read returned non-string content")
        chunks.append(chunk)
        offset += int(data.get("bytes") or 0)
        if offset > args.max_total_bytes:
            raise SystemExit(
                f"artifact exceeds --max-total-bytes={args.max_total_bytes}")
        if data.get("eof"):
            break
        if int(data.get("bytes") or 0) <= 0:
            raise SystemExit("artifact_read made no progress")
    try:
        artifact = json.loads("".join(chunks))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"artifact is not valid JSON: {exc}") from exc
    if not isinstance(artifact, dict):
        raise SystemExit("artifact JSON root is not an object")
    return artifact


# The shared renderers, under their historical names.
from kernelbox.review_render import (  # noqa: E402
    find_report_b64 as _find_report_b64,  # noqa: F401  (historical re-export)
    find_report_bytes as _find_report_bytes,
    find_report_suffix as _find_report_suffix,
    find_sass as _find_sass,
    md_to_html as _md_to_html,  # noqa: F401  (historical re-export)
    render_bundle_html,
)


def _export_files(bundle: dict, sources: dict[str, dict], outdir: Path) -> list[str]:
    """Network-free export: write a bundle's review files to ``outdir`` from the bundle and its
    ``{source_id: artifact}`` map -> the written paths."""
    outdir.mkdir(parents=True, exist_ok=True)
    meta = bundle.get("metadata") if isinstance(bundle, dict) else None
    if not isinstance(meta, dict):
        meta = {}
    payload = bundle.get("payload") if isinstance(bundle, dict) else None
    if not isinstance(payload, dict):
        payload = {}
    bid = meta.get("id", "artifact")
    written: list[str] = []

    analysis = payload.get("analysis_markdown")
    if isinstance(analysis, str) and analysis.strip():
        p = outdir / f"{bid}.analysis.md"
        p.write_text(analysis)
        written.append(str(p))

    manifest = {
        "metadata": meta,
        "summary": {k: payload.get(k) for k in (
            "title", "kind", "sources", "source_artifact_ids", "review_state",
            "created_by", "how_to_review")},
    }
    p = outdir / f"{bid}.manifest.json"
    p.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    written.append(str(p))

    try:
        html_path = outdir / f"{bid}.review.html"
        html_path.write_text(render_bundle_html(bundle, sources))
        written.append(str(html_path))
    except Exception as exc:                           # noqa: BLE001
        print(f"  ! HTML render skipped: {exc}")

    # Bytes through _find_report_bytes, so a zlib-compressed report exports as a real file.
    def _report(pay, sid):
        # The suffix matters: Nsight refuses a ``.ncu-repz`` saved as ``.ncu-rep``.
        try:
            return _find_report_bytes(pay), _find_report_suffix(pay)
        except Exception as exc:                           # noqa: BLE001
            print(f"  ! failed to decode .ncu-rep for {sid}: {exc}")
            return None, ".ncu-rep"

    targets: list[tuple[str, bytes | None, str, str | None]] = []
    emb = payload.get("embedded_report")
    if isinstance(emb, dict) and (emb.get("report_b64")
                                  or emb.get("report_zlib_b64")):
        # The same bounded reader, the embedded block's filename deciding the suffix.
        rb, suffix = _report(payload, emb.get("source_artifact_id") or bid)
        targets.append((emb.get("source_artifact_id") or bid, rb, suffix,
                        None))
    src_ids = payload.get("source_artifact_ids")
    if isinstance(src_ids, list) and src_ids:
        for sid in src_ids:
            spay = sources.get(sid, {}).get("payload", {}) \
                if isinstance(sources.get(sid), dict) else {}
            rb, suffix = _report(spay, sid)
            targets.append((sid, rb, suffix, _find_sass(spay)))
    elif not emb:
        rb, suffix = _report(payload, bid)
        targets.append((bid, rb, suffix, _find_sass(payload)))

    for sid, rb, suffix, sass in targets:
        if rb:
            try:
                (outdir / f"{sid}{suffix}").write_bytes(rb)
                written.append(str(outdir / f"{sid}{suffix}"))
            except Exception as exc:                       # noqa: BLE001
                print(f"  ! failed to write {suffix} for {sid}: {exc}")
        if sass:
            (outdir / f"{sid}.sass").write_text(sass)
            written.append(str(outdir / f"{sid}.sass"))

    # No source SASS written: fall back to the bundle's excerpt.
    if not any(w.endswith(".sass") for w in written):
        excerpt = payload.get("sass_excerpt")
        if isinstance(excerpt, str) and excerpt.strip():
            (outdir / f"{bid}.sass").write_text(excerpt)
            written.append(str(outdir / f"{bid}.sass"))
    return written


def _cmd_export(args) -> None:
    bundle = asyncio.run(_read_full_artifact_json(args, args.artifact_id))
    payload = bundle.get("payload") or {}
    sources: dict[str, dict] = {}
    for sid in (payload.get("source_artifact_ids") or []):
        try:
            sources[sid] = asyncio.run(_read_full_artifact_json(args, sid))
        except SystemExit as exc:
            print(f"  ! could not read source {sid}: {exc} "
                  "(you may not have been granted access)")
    written = _export_files(bundle, sources, Path(args.output_dir))
    print(f"Exported {len(written)} file(s) to {args.output_dir}:")
    for w in written:
        print("  " + w)
    html_files = [w for w in written if w.endswith(".review.html")]
    if html_files:
        print("\nBrowser review summary:")
        for f in html_files:
            print(f"  open {f}")
    # Both open in ncu-ui; keep the suffix on disk.
    ncu_files = [w for w in written
                 if w.endswith(".ncu-rep") or w.endswith(".ncu-repz")]
    if ncu_files:
        print("\nOpen in Nsight Compute:")
        for f in ncu_files:
            print(f"  ncu-ui {f}")
    else:
        print("\n(no .ncu-rep found — the profile may have omitted the full "
              "report at large shapes; analysis + sass + manifest are still "
              "exported)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcp-url", default="")
    parser.add_argument("--mcp-token", default="")
    parser.add_argument("--mcp-open-timeout-s", type=float, default=120.0)
    parser.add_argument("--mcp-call-timeout-s", type=float, default=120.0)
    parser.add_argument("--mcp-progress-interval-s", type=float, default=10.0)
    sub = parser.add_subparsers(dest="cmd", required=True)

    list_p = sub.add_parser("list")
    list_p.add_argument("--limit", type=int, default=20)
    list_p.add_argument("--include-all", action="store_true")
    list_p.add_argument("--kind", default="")
    list_p.add_argument("--json", action="store_true")
    list_p.set_defaults(func=_cmd_list)

    read_p = sub.add_parser("read")
    read_p.add_argument("artifact_id")
    read_p.add_argument("--offset", type=int, default=0)
    read_p.add_argument("--max-bytes", type=int, default=1024 * 1024)
    read_p.add_argument("--decode-json", action="store_true")
    read_p.add_argument("--json", action="store_true")
    read_p.add_argument("--output", default="")
    read_p.add_argument(
        "--timings-only", action="store_true",
        help="Print artifact metadata and timing fields without content.")
    read_p.set_defaults(func=_cmd_read)

    export_p = sub.add_parser(
        "export",
        help="Export a review bundle (or any profile artifact) to local "
             "files: <id>.ncu-rep (open in Nsight), .sass, .analysis.md, "
             ".manifest.json. The human side of the LLM review handoff.")
    export_p.add_argument("artifact_id")
    export_p.add_argument("--output-dir", default="./review")
    export_p.add_argument(
        "--max-bytes", type=int, default=4 * 1024 * 1024,
        help="Bytes to request per artifact_read call; server may cap this.")
    export_p.add_argument(
        "--max-total-bytes", type=int, default=80 * 1024 * 1024,
        help="Maximum total artifact size to fetch (default 80 MiB: a 50 MiB NCU "
             "report is filed as up to 72 MiB of JSON).")
    export_p.set_defaults(func=_cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
