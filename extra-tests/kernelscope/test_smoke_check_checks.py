"""smoke_check's checks match the current serve.

The boundary check must accept a dedicated box's own GPU as well as Modal,
judged by which boundary the serve names as its default, and the textedit
dump needs a timeout long enough for a cold dump (about 18 s).
"""
import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "..", "studio", "kernelscope", "scripts", "smoke_check.py")

BOX = {"name": "workstation", "url": "http://127.0.0.1:18001/mcp"}
MODAL = {"name": "modal",
         "url": "https://example--kernelbox-mcp-server.modal.run/mcp"}


def _smoke():
    spec = importlib.util.spec_from_file_location("_smoke_checks", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._SERVE_URL = "http://serve"
    mod._VIEWER_URL = "http://viewer"
    mod._KERNEL, mod._FUNCTION = "k", "_Z1kPf"
    return mod


def _serving(monkeypatch, c, replies):
    """Answer _request from `replies` (path -> dict); record every call."""
    calls = []

    def fake(url, timeout, body=None):
        path = url.split("http://serve", 1)[-1].split("?", 1)[0]
        calls.append((path, timeout, body))
        if path not in replies:
            raise c.Fail(f"HTTP 404 [?]: {path}")
        return replies[path]
    monkeypatch.setattr(c, "_request", fake)
    return calls


def _boundary(default, entries, gpu):
    return {"ok": True, "boundary": default, "default_boundary": default,
            "gpu_type": "B300", "boundaries": entries,
            "server_status": {"backends": {"gpu": gpu},
                              "gpu_queue": {"waiting": 0, "active_count": 0},
                              "uptime_s": 1.0}}


# ---- the removed /api/journal and store checks ------------------------------

def test_no_check_calls_the_removed_journal_endpoint(monkeypatch):
    c = _smoke()
    assert "journal" not in [key for key, _, _ in c._CHECKS]
    paths = []

    def record(url, timeout, body=None):
        paths.append(url.split("?", 1)[0])
        raise c.Fail("recorded")
    monkeypatch.setattr(c, "_request", record)
    for key, _, fn in c._CHECKS:
        if key == "vsass_offline":      # no server
            continue
        with pytest.raises(c.Fail):
            fn()
    assert "http://serve/api/status" in paths
    assert not [p for p in paths if p.endswith("/api/journal")], paths


# ---- boundary: the configured default, not a hard-coded Modal ---------------

def test_dedicated_default_boundary_with_a_local_gpu_passes(monkeypatch):
    c = _smoke()
    _serving(monkeypatch, c, {"/api/boundary": _boundary(
        "workstation", [MODAL, BOX], "local")})
    assert c.check_boundary().startswith("workstation (B300) gpu=local")


def test_modal_default_boundary_with_a_modal_gpu_passes(monkeypatch):
    c = _smoke()
    _serving(monkeypatch, c, {"/api/boundary": _boundary(
        "modal", [MODAL, BOX], "modal")})
    assert "gpu=modal" in c.check_boundary()


@pytest.mark.parametrize("payload", [
    # a dedicated box whose MCP server moved runs to Modal
    _boundary("workstation", [MODAL, BOX], "modal"),
    # a Modal boundary that reports a local GPU
    _boundary("modal", [MODAL, BOX], "local"),
    # no backend reported at all
    _boundary("workstation", [MODAL, BOX], None),
    # the probe answered for a boundary other than the default
    {**_boundary("workstation", [MODAL, BOX], "local"),
     "default_boundary": "modal"},
    # the default boundary is not in the registry
    _boundary("workstation", [MODAL], "local"),
])
def test_boundary_check_fails_closed(monkeypatch, payload):
    c = _smoke()
    _serving(monkeypatch, c, {"/api/boundary": payload})
    with pytest.raises(c.Fail):
        c.check_boundary()


# ---- textedit dump: a cold dump outlasts the plain 10 s timeout -------------

def test_dump_timeout_covers_a_cold_dump(monkeypatch):
    c = _smoke()
    calls = _serving(monkeypatch, c, {"/api/sass_textedit": {
        "ok": True, "n_instructions": 3, "text": "EXIT ;",
        "base_sha256": "a" * 64}})
    c.check_dump()
    (path, timeout, body), = calls
    assert body == {"name": "k", "function": "_Z1kPf", "dump_only": True, "base": True}
    assert timeout >= 30, "a cold dump can take about 18 s"


def test_function_help_asks_for_the_mangled_symbol():
    c = _smoke()
    what = dict((flag, what) for flag, _, what in c._TARGETS)["--function"]
    assert "mangled" in what


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
