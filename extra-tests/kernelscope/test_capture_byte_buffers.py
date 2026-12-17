"""The capture recorder never copies the contents of an int8 or uint8 buffer into a launch, because such bytes may be
packed weights or another tensor's data, while small wider integer buffers still ship. The shipped zipapp matches its
source."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / "studio" / "kernelscope" / "capture"
sys.path.insert(0, str(CAPTURE))

from kscope_capture import launch  # noqa: E402


def _copied_bytes(monkeypatch, dtype):
    fake = SimpleNamespace(synchronize=lambda: None, read=lambda addr, n: bytes(n))
    monkeypatch.setattr(launch, "driver", lambda: fake)
    monkeypatch.setattr(launch, "_digest", lambda *a, **k: None)
    named = launch.Named("x", "x", 1 << 20, base=1 << 20, nbytes=2048, dtype=dtype)
    _, content, _ = launch.LaunchCapture._snapshot(None, [named])
    return len(content.get(named.base, b""))


def test_byte_buffers_are_not_copied(monkeypatch):
    assert _copied_bytes(monkeypatch, "int8") == 0
    assert _copied_bytes(monkeypatch, "uint8") == 0


def test_wider_integer_buffers_still_ship(monkeypatch):
    assert _copied_bytes(monkeypatch, "int32") == 2048
    assert _copied_bytes(monkeypatch, "float16") == 0


def test_a_byte_view_of_a_shared_allocation_withholds_it_in_either_order(monkeypatch):
    fake = SimpleNamespace(synchronize=lambda: None, read=lambda addr, n: bytes(n))
    monkeypatch.setattr(launch, "driver", lambda: fake)
    monkeypatch.setattr(launch, "_digest", lambda *a, **k: None)
    base = 1 << 20
    for order in (("int32", "uint8"), ("uint8", "int32"), ("int32", "int8")):
        named = [launch.Named(f"v{i}", f"v{i}", base, base=base, nbytes=128, dtype=dt) for i, dt in enumerate(order)]
        _, content, _ = launch.LaunchCapture._snapshot(None, named)
        assert content == {}, order
        assert launch._withheld_bases(named) == {base}, order
    opaque = [launch.Named("v0", "v0", base, base=base, nbytes=128, dtype="int32"),
              launch.Named("v1", "v1", base, base=base, nbytes=128, dtype="int32", opaque=True)]
    _, content, _ = launch.LaunchCapture._snapshot(None, opaque)
    assert content == {} and launch._withheld_bases(opaque) == {base}
    plain = [launch.Named("v0", "v0", base, base=base, nbytes=128, dtype="int32")]
    assert launch._withheld_bases(plain) == set()


def test_shipped_zipapp_matches_its_source():
    done = subprocess.run([sys.executable, str(CAPTURE / "build_pyz.py"), "--check"], capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
