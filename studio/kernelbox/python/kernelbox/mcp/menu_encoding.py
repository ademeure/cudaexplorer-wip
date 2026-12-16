"""Compress only the public MCP tool menu on a personal Modal router."""
import gzip
import json
import re

from starlette.datastructures import Headers, MutableHeaders

from kernelbox.mcp.tools import registry


def _wants_gzip(headers):
    # Require gzip by name. Honor identity preference and decline ambiguous weights.
    weights = {}
    for value in headers.getlist("accept-encoding"):
        for part in value.lower().split(","):
            coding, sep, option = part.strip().partition(";")
            coding = coding.strip()
            if coding not in ("gzip", "identity"):
                continue
            if coding in weights or (sep and not re.fullmatch(
                    r"q\s*=\s*(?:0(?:\.[0-9]{0,3})?|1(?:\.0{0,3})?)", option.strip())):
                return False
            weights[coding] = float(option.partition("=")[2]) if sep else 1.0
    quality = weights.get("gzip", 0)
    return quality > 0 and quality >= weights.get("identity", 0)


def _catalog(body):
    # The SDK's complete tools/list envelope. Leave string IDs, extensions,
    # errors, calls (including their structured data) and unfamiliar formats alone.
    if not 4096 <= len(body) <= 512 * 1024 or b'"tools":' not in body[:128]:
        return False
    try:
        msg = json.loads(body)
    except (ValueError, RecursionError):
        return False
    if (not isinstance(msg, dict) or msg.keys() != {"jsonrpc", "id", "result"}
            or msg["jsonrpc"] != "2.0" or type(msg["id"]) is not int):
        return False
    result = msg["result"]
    if not isinstance(result, dict) or result.keys() != {"tools"}:
        return False
    tools = result["tools"]
    fields = {"name", "description", "inputSchema", "outputSchema"}
    return (isinstance(tools, list) and len(tools) == len(registry.ORDER)
            and all(isinstance(t, dict) and t.keys() <= fields and t.get("name") == name
                    for t, name in zip(tools, registry.ORDER)))


def gzip_tool_menu(app):
    """Keep only the headers until the first body event. Never collect chunks."""
    async def dispatch(scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await app(scope, receive, send)
        start = None

        async def send_reply(msg):
            nonlocal start
            if msg["type"] == "http.response.start" and msg["status"] == 200:
                headers = Headers(raw=msg.get("headers", []))
                if (headers.get("content-type") == "application/json"
                        and "content-length" in headers and "content-encoding" not in headers):
                    start = msg
                    return
            if start is not None:
                pending, start = start, None
                body = msg.get("body", b"")
                if msg["type"] == "http.response.body" and not msg.get("more_body") and _catalog(body):
                    pending = dict(pending)
                    headers = MutableHeaders(scope=pending)
                    headers["Vary"] = ", ".join([*headers.getlist("Vary"), "Accept-Encoding"])
                    if _wants_gzip(Headers(raw=scope.get("headers", []))):
                        packed = gzip.compress(body, compresslevel=1, mtime=0)
                        headers["Content-Length"] = str(len(packed))
                        headers["Content-Encoding"] = "gzip"
                        msg = dict(msg, body=packed)
                await send(pending)
            await send(msg)

        return await app(scope, receive, send_reply)
    return dispatch
