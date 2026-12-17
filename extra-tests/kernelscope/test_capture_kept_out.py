"""The capture recorder copies a buffer's contents into a launch only where it knows exactly which bytes are the
argument's. An integer allocation that overlaps a floating-point argument anywhere ships nothing, whichever argument
comes first, and so does an argument sized only by the allocator block or driver allocation around it, which can hold
an earlier allocation's bytes past its end. That one is named with the reason."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio" / "kernelscope" / "capture"))

from kscope_capture import launch  # noqa: E402

X, Y = 1 << 20, 1 << 24


def _snapshot(monkeypatch, named):
    fake = SimpleNamespace(synchronize=lambda: None, read=lambda addr, n: bytes(n))
    monkeypatch.setattr(launch, "driver", lambda: fake)
    monkeypatch.setattr(launch, "_digest", lambda *a, **k: None)
    before, content, left_out = launch.LaunchCapture._snapshot(None, named)
    assert set(before) == {n.base for n in named}
    return content, left_out


def test_an_integer_allocation_overlapping_a_floating_point_argument_ships_nothing(monkeypatch):
    ints = launch.Named("y", "y", Y, base=Y, nbytes=4096, dtype="int32")
    # a float tensor over storage made 256 bytes into the integer tensor's allocation
    inside = launch.Named("f", "f", Y + 256, base=Y + 256, nbytes=256, dtype="float32")
    for named in ([ints, inside], [inside, ints]):
        content, _left_out = _snapshot(monkeypatch, named)
        assert Y not in content, [n.name for n in named]
    # POSITIVE CONTROL: the same float tensor in an allocation of its own leaves the integer contents in
    apart = launch.Named("f", "f", X, base=X, nbytes=256, dtype="float32")
    for named in ([ints, apart], [apart, ints]):
        content, _left_out = _snapshot(monkeypatch, named)
        assert set(content) == {Y}, [n.name for n in named]


def test_an_argument_sized_by_its_allocation_ships_nothing_and_says_why(monkeypatch):
    for source in ("allocator", "driver"):
        sized = launch.Named("y", "y", Y, base=Y, nbytes=512, dtype="int32", shape=[17], source=source)
        content, left_out = _snapshot(monkeypatch, [sized])
        assert content == {} and set(left_out) == {Y}, source
        assert "allocator block or driver allocation" in left_out[Y]
    # POSITIVE CONTROL: an argument whose own storage gives its extent ships
    exact = launch.Named("y", "y", Y, base=Y, nbytes=68, dtype="int32", shape=[17])
    content, left_out = _snapshot(monkeypatch, [exact])
    assert content == {Y: bytes(68)} and left_out == {}
