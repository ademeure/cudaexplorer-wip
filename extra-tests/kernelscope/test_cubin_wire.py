from __future__ import annotations
import base64
import hashlib
import pytest
from lineinfo_split import mcp_exec
from rsi_core import mcp


CUBIN = (b"\x7fELF" + b"\x00" * 60) * 200


SMALL = b"\x7fELF" + b"\x00" * 60


SHA = hashlib.sha256(CUBIN).hexdigest()


def _wait_memoized(sha, timeout=5.0):
    """Poll until the stage-behind thread lands the memo (hermetic-fast)."""
    import time
    from lineinfo_split import kbox_client as kc
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        with kc._staged_lock:
            if any(k[-1] == sha for k in kc._staged):
                return True
        time.sleep(0.01)
    return False


@pytest.fixture
def staged(monkeypatch):
    calls = []

    def fake_stage(data, *, sha256=None, timeout_s=None):
        calls.append((bytes(data), sha256))
        return f"staging/blob-{sha256}.bin"

    from lineinfo_split import kbox_client as kc
    monkeypatch.setattr(mcp_exec.kbox_client, "stage_blob", fake_stage)
    monkeypatch.setattr(mcp, "resolve_boundary",
                        lambda: ("mock://boundary", None))
    kc.forget_staged()
    with kc._staged_lock:
        kc._behind_pending.clear()
    yield calls
    kc.forget_staged()


def test_caps_off_is_inline_b64(staged):
    out = mcp_exec.cubin_wire(CUBIN, caps={"cubin_file": False})
    assert out == base64.b64encode(CUBIN).decode()
    assert staged == []


def test_caps_on_big_cubin_stages_behind(staged):
    """STAGE-BEHIND: a fresh cubin rides inline THIS dispatch
    (no 1-2 s first-touch inside the item span) while the upload runs on a
    daemon thread; once memoized, the same cubin rides as a reference."""
    out = mcp_exec.cubin_wire(CUBIN, caps={"cubin_file": True})
    assert out == base64.b64encode(CUBIN).decode()
    assert _wait_memoized(SHA)
    assert staged == [(CUBIN, SHA)]
    out2 = mcp_exec.cubin_wire(CUBIN, caps={"cubin_file": True})
    assert out2 == {"file": f"staging/blob-{SHA}.bin", "sha256": SHA}
    assert staged == [(CUBIN, SHA)]


def test_small_cubin_stays_inline_even_with_caps(staged):
    out = mcp_exec.cubin_wire(SMALL, caps={"cubin_file": True})
    assert out == base64.b64encode(SMALL).decode()
    assert staged == []
