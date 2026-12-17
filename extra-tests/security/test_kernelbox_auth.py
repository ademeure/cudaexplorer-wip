"""KernelBox MCP's token check (kernelbox.mcp.auth.make_auth_app), the gate in front of every tool, called as an
ASGI app with a stand-in for the MCP server behind it."""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("starlette")
from kernelbox.mcp import auth  # noqa: E402
from kernelbox.mcp.state import ServerState  # noqa: E402

TOKEN = "sk-kbox-" + "test-token-0123456789abcdefghijklmnop"


@pytest.fixture
def gate():
    st = ServerState()
    reached = []

    async def tools(scope, receive, send):
        reached.append(scope)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    app = auth.make_auth_app(st, tools, tokens={TOKEN: {"agent_id": "agent", "tier": "standard"}})

    def call(headers=(), path="/mcp", method="POST", query=b""):
        sent = []

        async def send(msg):
            sent.append(msg)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {"type": "http", "method": method, "path": path, "query_string": query,
                 "headers": [(k.lower().encode(), v.encode()) for k, v in headers]}
        asyncio.run(app(scope, receive, send))
        start = next(m for m in sent if m["type"] == "http.response.start")
        return start["status"], {k.decode().lower(): v.decode() for k, v in start.get("headers", [])}

    call.reached = reached
    yield call
    st.close()


def test_no_token_or_a_wrong_one_is_refused(gate):
    status, headers = gate()
    assert status == 401 and headers.get("www-authenticate", "").startswith("Bearer")
    assert gate([("Authorization", "Bearer sk-kbox-wrong")])[0] == 401
    assert gate([("Authorization", TOKEN)])[0] == 401              # no Bearer scheme
    assert not gate.reached


def test_the_token_opens_the_tools(gate):
    assert gate([("Authorization", f"Bearer {TOKEN}")])[0] == 200
    assert len(gate.reached) == 1


def test_a_repeated_authorization_header_is_refused(gate):
    status, _ = gate([("Authorization", f"Bearer {TOKEN}"), ("Authorization", "Bearer sk-kbox-wrong")])
    assert status == 400 and not gate.reached


def test_a_token_in_the_query_string_is_not_accepted(gate):
    assert gate(query=f"token={TOKEN}".encode())[0] == 401
    assert gate(path="/sse", method="GET", query=f"token={TOKEN}".encode())[0] == 401
    assert not gate.reached
