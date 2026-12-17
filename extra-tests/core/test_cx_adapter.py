"""cx.py as an agent's MCP client sees it: the server's own instructions through the stdio
adapter, client setups that each client reads, and refusals that state the real cause."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import tomllib
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("cx", ROOT / "cx.py")
cx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cx)

UPSTREAM = """
import sys
from mcp.server.fastmcp import FastMCP
app = FastMCP("KernelScope", instructions="UPSTREAM: start with list_kernels", host="127.0.0.1", port=int(sys.argv[1]))
@app.tool()
def list_kernels(limit: int = 3) -> dict:
    return {"ok": True, "total": 0}
app.run("streamable-http")
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def local_config(tmp_path, port):
    path = tmp_path / "cudaexplorer.json"
    path.write_text(json.dumps({"app": "cudaexplorer", "cpu_only": True, "local": True,
                                "studio": {"port": port, "gpu_provider": None}}))
    path.chmod(0o600)
    return path


async def initialize(config):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "cx.py"), "--config", str(config),
                                                                 "--studio", "mcp"], env=dict(os.environ))
    async with stdio_client(params) as streams:
        async with ClientSession(*streams) as session:
            reply = await session.initialize()
            refused = await session.call_tool("run", {"name": "x"})
            return reply.instructions, refused


def test_the_adapter_passes_on_the_servers_instructions(tmp_path):
    port = free_port()
    upstream = subprocess.Popen([sys.executable, "-c", UPSTREAM, str(port)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        until = time.monotonic() + 30
        while socket.socket().connect_ex(("127.0.0.1", port)) and time.monotonic() < until:
            time.sleep(0.1)
        instructions, refused = asyncio.run(initialize(local_config(tmp_path, port)))
    finally:
        upstream.terminate()
        upstream.wait()
    assert instructions == "UPSTREAM: start with list_kernels"
    # A CPU-only installation says so, rather than asking for --boundary.
    assert refused.isError and "only CPUs" in refused.content[0].text


def test_an_unreachable_server_still_gets_short_instructions(tmp_path):
    instructions, _ = asyncio.run(initialize(local_config(tmp_path, free_port())))
    assert instructions == cx.FALLBACK_INSTRUCTIONS["studio"]


SERVERS = {"kernelscope": {"type": "stdio", "command": "/usr/bin/uv",
                           "args": ["run", "--script", "/x y/cx.py", "--studio", "mcp"],
                           "env": {"UV_CACHE_DIR": "/c"}}}


def test_each_client_gets_its_own_format():
    assert json.loads(cx.client_setup(SERVERS, "cursor")) == {"mcpServers": SERVERS}
    codex = tomllib.loads(cx.client_setup(SERVERS, "codex"))["mcp_servers"]["kernelscope"]
    assert codex["args"][2] == "/x y/cx.py" and codex["env"] == {"UV_CACHE_DIR": "/c"}
    assert codex["tool_timeout_sec"] >= 300 and codex["startup_timeout_sec"] > 10
    wide = {"k": {**SERVERS["kernelscope"], "args": ["/Users/\U0001f973/cx.py"]}}
    assert tomllib.loads(cx.client_setup(wide, "codex"))["mcp_servers"]["k"]["args"] == ["/Users/\U0001f973/cx.py"]
    claude = shlex.split(cx.client_setup(SERVERS, "claude-code"))
    assert claude[:6] == ["claude", "mcp", "add-json", "--scope", "user", "kernelscope"]
    assert json.loads(claude[6]) == {**SERVERS["kernelscope"], "timeout": cx.TOOL_TIMEOUT_S * 1000}


def test_refusals_state_the_cause():
    from mcp import McpError
    from mcp.types import ErrorData

    error = McpError(ErrorData(code=-32602, message="unknown tool 'nope'"))
    message = cx.failed("studio", ExceptionGroup("task group", [error]))
    assert message == "KernelScope refused the request: unknown tool 'nope'"
    # The SDK raises the same class for a dropped connection, when a paid job may still run.
    closed = McpError(ErrorData(code=-32000, message="Connection closed"))
    assert "may still be running" in cx.failed("studio", closed)
    # The SDK turns any HTTP 404, such as a stopped app or a wrong URL, into code 32600.
    gone = cx.failed("studio", McpError(ErrorData(code=32600, message="Session terminated")))
    assert "refused" not in gone and "404 Not Found" in gone and "may still be running" in gone
    invalid = McpError(ErrorData(code=-32600, message="bad request"))
    assert cx.failed("studio", invalid) == "KernelScope refused the request: bad request"
    cpu = SimpleNamespace(cpu_only=True, boundary=None, gpu_type=None)
    with pytest.raises(ValueError, match="only CPUs"):
        cx.checked("studio", "profile", {"name": "k"}, cpu)
    assert cx.checked("studio", "sass_check", {"text": "NOP ;"}, cpu) == {"text": "NOP ;"}


def test_a_second_launcher_keeps_the_first_ones_client_files(tmp_path, monkeypatch):
    from contextlib import ExitStack
    sys.path.insert(0, str(ROOT / "scripts"))
    import worker_access

    monkeypatch.setenv("HOME", str(tmp_path))
    with ExitStack() as first:
        folder = worker_access.session_folder(8764, tmp_path / "data", first)
        (folder / "cudaexplorer.json").write_text("{}")
        with ExitStack() as second, pytest.raises(SystemExit, match="Another launcher"):
            worker_access.session_folder(8764, tmp_path / "data", second)
        assert (folder / "cudaexplorer.json").exists()
    assert not folder.exists()


def test_a_macs_launch_key_reaches_the_studio_in_its_own_header(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import worker_access
    from scripts.clients import LaunchKey, session

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "session"
    folder.mkdir(mode=0o700)
    record = worker_access.studio_session(8764, folder, worker=None, provider=None, launch_key="K" * 43)
    clients, provider = session(record, allow_local=True, allow_agent=True)
    url, token = clients["studio"]
    assert (url, provider) == ("http://127.0.0.1:8764/mcp", None) and isinstance(token, LaunchKey)
    assert cx.auth_headers(token) == {"X-KScope-Launch-Key": "K" * 43} and cx.own_studio(token)
    # a Linux studio's record carries no key, and its client sends nothing
    plain = worker_access.studio_session(8765, folder, worker=None, provider=None)
    assert session(plain, allow_local=True)[0]["studio"][1] is None and cx.auth_headers(None) == {}


@pytest.mark.parametrize("key", [None, "K" * 43])
def test_a_keyed_local_studio_on_a_mac_is_still_told_it_is_a_local_studio(tmp_path, monkeypatch, key):
    """A Mac's launch key made the token a LaunchKey, which the check for a local studio (token None)
    missed, so a local CPU studio asked for GPU work was sent to deploy.py instead of told to restart with --gpu or
    --modal, and a KernelBox call got the hosted wording."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import worker_access

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "session"
    folder.mkdir(mode=0o700)
    record = worker_access.studio_session(8764, folder, worker=None, provider=None, launch_key=key)
    args = SimpleNamespace(config=record, env=None, kernelbox_only=False, role=None, boundary="modal")
    with pytest.raises(SystemExit, match="This studio runs on CPUs. Start it with --gpu or --modal"):
        cx.installation(args)
    args.boundary, args.role = None, "kbox"
    with pytest.raises(SystemExit, match="This local studio has no KernelBox server"):
        cx.installation(args)


def test_a_studio_with_a_local_worker_gets_its_own_key_not_the_workers_token(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import worker_access
    from scripts.clients import session

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "session"
    folder.mkdir(mode=0o700)
    for key in (None, "K" * 43):
        _, worker, _ = worker_access.local_clients(8766, folder, gpu=True)
        record = worker_access.studio_session(8764, folder, worker=worker, provider="local", launch_key=key)
        clients, provider = session(record, allow_local=True)
        assert provider == "local" and clients["studio"][1] == key and clients["kbox"][1] != key
