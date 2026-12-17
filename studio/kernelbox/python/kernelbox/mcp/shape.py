"""Pure kernel-source digest and server_status code identity."""
import hashlib


def _kernel_sources_digest(sources: list[str]) -> dict[str, object]:
    h = hashlib.sha256()
    per_source = []
    total = 0
    for source in sources:
        raw = source.encode("utf-8")
        total += len(raw)
        h.update(str(len(raw)).encode("ascii"))
        h.update(b"\0")
        h.update(raw)
        per_source.append({
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        })
    return {
        "sha256": h.hexdigest(),
        "bytes": total,
        "count": len(sources),
        "sources": per_source,
    }


_STALE_CODE_HINT = ("source files changed after this server started; a "
                    "stdio MCP server keeps running old code — restart "
                    "the session or use the HTTP daemon")


def _code_status(code_version, started_at, stale_code) -> dict:
    block: dict[str, object] = {
        "code_version": dict(code_version or {}),
        "started_at": started_at,
        "stale_code": bool(stale_code),
    }
    if block["stale_code"]:
        block["stale_hint"] = _STALE_CODE_HINT
    return block
