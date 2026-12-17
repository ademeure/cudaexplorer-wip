"""Record/clone limit behavior of RecordingInterpreter.

TORCH_GRAPH_RECORD_LIMIT_BYTES drops oversized values and tracks their
names. TORCH_GRAPH_CLONE_LIMIT_BYTES stores oversized values as views —
they alias live storage by design (documented drift).
"""
import torch
import torch.fx as fx

from torch_graph._utils import RecordingInterpreter


def _mk_gm():
    class M(torch.nn.Module):
        def forward(self, x):
            return (x + 1) * 2

    return fx.symbolic_trace(M())


def test_record_limit_tracks_skipped(monkeypatch):
    monkeypatch.setenv("TORCH_GRAPH_RECORD_LIMIT_BYTES", "8")
    interp = RecordingInterpreter(_mk_gm())
    interp.run(torch.ones(4))  # every fp32 value is 16 bytes > 8
    assert interp.record_skipped
    assert not set(interp.record_skipped) & set(interp.recorded)


def test_default_clones_no_drift(monkeypatch):
    monkeypatch.delenv("TORCH_GRAPH_RECORD_LIMIT_BYTES", raising=False)
    monkeypatch.delenv("TORCH_GRAPH_CLONE_LIMIT_BYTES", raising=False)
    interp = RecordingInterpreter(_mk_gm())
    x = torch.ones(4)
    interp.run(x)
    x.add_(5)
    assert torch.all(interp.recorded["x"] == 1)  # clone: no drift


def test_clone_limit_stores_aliasing_view(monkeypatch):
    monkeypatch.delenv("TORCH_GRAPH_RECORD_LIMIT_BYTES", raising=False)
    monkeypatch.setenv("TORCH_GRAPH_CLONE_LIMIT_BYTES", "8")
    interp = RecordingInterpreter(_mk_gm())
    x = torch.ones(4)
    interp.run(x)
    x.add_(5)
    # documented behavior: over the limit the recording is a view and drifts
    assert torch.all(interp.recorded["x"] == 6)
