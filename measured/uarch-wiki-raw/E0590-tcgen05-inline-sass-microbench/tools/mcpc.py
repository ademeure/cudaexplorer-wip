#!/usr/bin/env python3
"""Minimal streamable-HTTP MCP client. Usage:
  mcpc.py <kbox|studio> list
  mcpc.py <kbox|studio> call <tool> '<json args>'  (or @file.json)
"""
import json, os, sys, urllib.request, ssl, time

SERVERS = {
    "kbox": ("KBOX_MCP_URL", "KBOX_AGENT_TOKEN"),
    "studio": ("STUDIO_MCP_URL", "STUDIO_AGENT_TOKEN"),
}
CA = "<path/to/ca-bundle.crt>"  # placeholder
STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".sess_{}")

def ctx():
    c = ssl.create_default_context(cafile=CA if os.path.exists(CA) else None)
    return c

def post(srv, payload, sid=None, timeout=900):
    url = os.environ[SERVERS[srv][0]]
    tok = os.environ.get(SERVERS[srv][1], "")
    h = {"Content-Type": "application/json",
         "Accept": "application/json, text/event-stream",
         "Authorization": "Bearer " + tok}
    if sid: h["Mcp-Session-Id"] = sid
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=h, method="POST")
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    handlers = [urllib.request.HTTPSHandler(context=ctx())]
    if proxy: handlers.append(urllib.request.ProxyHandler({"https": proxy, "http": proxy}))
    op = urllib.request.build_opener(*handlers)
    r = op.open(req, timeout=timeout)
    new_sid = r.headers.get("Mcp-Session-Id") or sid
    body = r.read().decode("utf-8", "replace")
    ct = r.headers.get("Content-Type", "")
    msgs = []
    if "text/event-stream" in ct:
        for block in body.split("\n\n"):
            data = "\n".join(l[5:].lstrip() for l in block.splitlines() if l.startswith("data:"))
            if data.strip():
                try: msgs.append(json.loads(data))
                except Exception: pass
    elif body.strip():
        msgs.append(json.loads(body))
    return new_sid, msgs

def session(srv):
    p = STATE.format(srv)
    if os.path.exists(p):
        return open(p).read().strip()
    sid, msgs = post(srv, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                   "clientInfo": {"name": "mcpc", "version": "0.1"}}})
    post(srv, {"jsonrpc": "2.0", "method": "notifications/initialized"}, sid)
    if sid: open(p, "w").write(sid)
    return sid

def rpc(srv, method, params, retry=True):
    sid = session(srv)
    try:
        sid2, msgs = post(srv, {"jsonrpc": "2.0", "id": int(time.time()*1000) % 10**9,
                                "method": method, "params": params}, sid)
    except urllib.error.HTTPError as e:
        if retry and e.code in (400, 404):
            try: os.remove(STATE.format(srv))
            except FileNotFoundError: pass
            return rpc(srv, method, params, retry=False)
        sys.stderr.write(f"HTTP {e.code}: {e.read().decode()[:2000]}\n"); raise
    for m in msgs:
        if "result" in m or "error" in m:
            return m
    return msgs

if __name__ == "__main__":
    srv, cmd = sys.argv[1], sys.argv[2]
    if cmd == "init":
        try: os.remove(STATE.format(srv))
        except FileNotFoundError: pass
        print(session(srv))
    elif cmd == "list":
        m = rpc(srv, "tools/list", {})
        tools = m["result"]["tools"]
        full = len(sys.argv) > 3
        for t in tools:
            if full:
                print("=" * 80); print(t["name"]); print(t.get("description", ""))
                print(json.dumps(t.get("inputSchema", {}), indent=1))
            else:
                print(t["name"], "-", (t.get("description") or "").split("\n")[0][:150])
    elif cmd == "call":
        a = sys.argv[4] if len(sys.argv) > 4 else "{}"
        if a.startswith("@"): a = open(a[1:]).read()
        m = rpc(srv, "tools/call", {"name": sys.argv[3], "arguments": json.loads(a)})
        if isinstance(m, dict) and "result" in m:
            res = m["result"]
            for c in res.get("content", []):
                if c.get("type") == "text": print(c["text"])
                else: print(json.dumps(c)[:5000])
            if res.get("structuredContent") and not res.get("content"):
                print(json.dumps(res["structuredContent"], indent=1))
            if res.get("isError"): sys.exit(2)
        else:
            print(json.dumps(m, indent=1)); sys.exit(3)
