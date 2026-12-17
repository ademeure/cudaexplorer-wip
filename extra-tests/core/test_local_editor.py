"""The GPU-free editor of uv run local.py: every listed asset and example loads, and only at its own address."""
import http.client
from http.server import ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("cx_local", ROOT / "local.py")
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)


@pytest.fixture(scope="module")
def editor():
    with ThreadingHTTPServer((local.HOST, 0), local.Editor) as server:
        server.assets = local.files()
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        yield server
        server.shutdown()


def get(server, path, host=None):
    port = server.server_port
    connection = http.client.HTTPConnection(local.HOST, port, timeout=10)
    try:
        connection.request("GET", path, headers={"Host": host or f"{local.HOST}:{port}"})
        reply = connection.getresponse()
        return reply.status, reply.getheader("Content-Type"), reply.read()
    finally:
        connection.close()


def test_every_asset_loads(editor):
    for path in editor.assets:
        status, kind, body = get(editor, path)
        assert status == 200 and kind and body, path


def test_every_listed_example_loads(editor):
    status, _, body = get(editor, "/examples")
    groups = json.loads(body)
    assert status == 200 and groups
    for _, names in groups:
        for name in names:
            assert get(editor, "/examples/" + name)[0] == 200, name


def test_other_hosts_and_paths_are_refused(editor):
    assert get(editor, "/", host=f"example.com:{editor.server_port}")[0] == 403
    assert get(editor, "/local.py")[0] == 404
