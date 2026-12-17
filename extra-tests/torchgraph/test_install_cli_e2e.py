"""End-to-end runs of ``python -m torch_graph install`` on a tiny CPU model.

A correct default run once had flags after the script silently ignored,
20 "materialize_tensor fell back to synthetic data" warnings, and
`training_summary.json` documented but never written. Each test here is one subprocess run (a few seconds).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_TORCHGRAPH = Path(__file__).resolve().parents[2] / "torchgraph"

# fc1/fc2 weights are above the 1000-element inline threshold, so the
# exporter takes its weight-file path (where the warnings came from).
_TRAIN = """\
import torch, torch.nn as nn
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 256); self.act = nn.GELU(); self.fc2 = nn.Linear(256, 64)
    def forward(self, x, y):
        return ((self.fc2(self.act(self.fc1(x))) - y) ** 2).mean()
torch.manual_seed(0)
model = MLP()
cm = torch.compile(model)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(1)
for step in range(3):
    x = torch.randn(4, 64, generator=g); y = torch.randn(4, 64, generator=g)
    loss = cm(x, y); loss.backward(); opt.step(); opt.zero_grad()
    print(f"step {step} loss {loss.item():.6f}")
"""


def _run(tmp_path, *argv):
    (tmp_path / "train.py").write_text(_TRAIN)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(_TORCHGRAPH), env.get("PYTHONPATH")) if p)
    r = subprocess.run(
        [sys.executable, "-m", "torch_graph", "install", *argv],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )
    out = r.stdout + "\n" + r.stderr
    assert r.returncode == 0, out[-4000:]
    return out, tmp_path / ".torch_graph_cache"


def test_default_run_is_quiet_and_writes_no_synthetic_tensors(tmp_path):
    out, cache = _run(tmp_path, "train.py")
    assert "step 2 loss" in out
    assert "fell back to synthetic" not in out, out[-4000:]
    # The managed run reads live parameters; a .pt of random stand-ins
    # for the optimizer's tensors helps nobody.
    assert list(cache.glob("*_aten.py"))
    assert not list(cache.glob("*.pt")), sorted(p.name for p in cache.iterdir())


def test_verify_after_the_script_prints_and_writes_the_summary(tmp_path):
    out, cache = _run(tmp_path, "train.py", "--verify=2")
    assert "Training verification: 2 steps" in out, out[-4000:]
    summary = json.loads((cache / "training_summary.json").read_text())
    assert len(summary["losses"]) == 2
    assert "fell back to synthetic" not in out


def test_record_steps_alone_writes_the_summary_at_exit(tmp_path):
    out, cache = _run(tmp_path, "--record-steps", "train.py")
    summary = json.loads((cache / "training_summary.json").read_text())
    assert len(summary["losses"]) == 3


def test_h5_after_the_script_writes_an_h5(tmp_path):
    pytest.importorskip("h5py")
    out, cache = _run(tmp_path, "train.py", "--h5", "--max-steps", "1")
    assert list(cache.glob("*.h5")), sorted(p.name for p in cache.iterdir())


def test_export_without_recorded_tensors_warns_once(tmp_path, caplog):
    """The plain export path keeps its random stand-ins (the harness needs a
    shape-correct input), but says so in one line, not one per tensor."""
    import logging

    import torch
    import torch.nn as nn

    from torch_graph.export import capture_aten_graphs, export_aten_program

    model = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64))
    _, capture = capture_aten_graphs(model, torch.randn(4, 64), run_backward=False)
    with caplog.at_level(logging.WARNING):
        export_aten_program(capture, str(tmp_path / "m_aten.py"), skip_weight_stubs=False)
    msgs = [r.getMessage() for r in caplog.records]
    assert not [m for m in msgs if "fell back to synthetic" in m], msgs
    synth = [m for m in msgs if "random stand-ins" in m]
    assert len(synth) == 1, msgs
    assert (tmp_path / "m_aten.pt").exists()


def test_record_steps_summary_survives_unpatch_and_chdir(tmp_path):
    """The summary goes to the cache the run started with, and an unpatch()
    in the script (which clears the losses) does not lose it."""
    (tmp_path / "away").mkdir()
    tail = ("\nimport os, torch_graph.auto_install as ai\n"
            "os.chdir('away')\nai.unpatch()\n")
    (tmp_path / "train.py").write_text(_TRAIN + tail)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(_TORCHGRAPH), env.get("PYTHONPATH")) if p)
    r = subprocess.run(
        [sys.executable, "-m", "torch_graph", "install", "--record-steps", "train.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    summary = json.loads(
        (tmp_path / ".torch_graph_cache" / "training_summary.json").read_text())
    assert len(summary["losses"]) == 3
    assert not (tmp_path / "away" / ".torch_graph_cache").exists()


def test_multi_fragment_export_warns_once(tmp_path, caplog):
    import logging

    import torch

    from torch_graph.export import capture_aten_graphs, export_aten_program

    w = torch.randn(64, 64)

    def f(x):
        y = x @ w
        torch._dynamo.graph_break()
        return (y * 2) @ w

    _, capture = capture_aten_graphs(f, torch.randn(32, 64), run_backward=False)
    assert len(capture.forward_graphs) == 2
    with caplog.at_level(logging.WARNING):
        export_aten_program(capture, str(tmp_path / "f_aten.py"), skip_weight_stubs=False)
    synth = [r.getMessage() for r in caplog.records if "random stand-ins" in r.getMessage()]
    assert len(synth) == 1, synth
