"""Behavioral tests for TorchGraph packaging, HTML escaping, and KBox integration."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from tg_opdump.format import ITEMSIZE
from torch_graph import kbox_remote, kbox_render
from torch_graph.visualizer import _semantic_op_color

ROOT = Path(__file__).resolve().parents[2] / "torchgraph"


def test_wheel_ships_viewer_assets(tmp_path):
    """Built torch-graph wheel includes viewer_template.html and h5web_bundle assets."""
    pytest.importorskip("setuptools")
    tree = tmp_path / "src"
    skip = shutil.ignore_patterns("__pycache__", "*.egg-info")
    tree.mkdir()
    shutil.copy2(ROOT / "pyproject.toml", tree)
    shutil.copy2(ROOT / "LICENSE", tree)
    shutil.copy2(ROOT / "README.md", tree)
    for pkg in ("torch_graph", "tg_opdump"):
        shutil.copytree(ROOT / pkg, tree / pkg, ignore=skip)
    out = tmp_path / "wheel"
    out.mkdir()
    build = subprocess.run(
        [sys.executable, "-c", "import sys, setuptools.build_meta as b; print(b.build_wheel(sys.argv[1]))", str(out)],
        cwd=tree, capture_output=True, text=True, timeout=300,
    )
    assert build.returncode == 0, build.stderr[-1000:]
    whl = out / build.stdout.strip().splitlines()[-1]
    with zipfile.ZipFile(whl) as z:
        names = set(z.namelist())
    assert "torch_graph/viewer_template.html" in names
    assert "torch_graph/h5web_bundle/h5web_bundle.js" in names
    assert "torch_graph/h5web_bundle/h5web_styles.css" in names
    assert "torch_graph/h5web_bundle/THIRD_PARTY_LICENSES.md" in names
    assert any(n.endswith("/licenses/LICENSE") for n in names)


def test_semantic_op_color_respects_boundaries():
    """Ops ending in t. or containing mm inside another word are not misclassified."""
    assert _semantic_op_color("aten.t.default") == "#636DA6"
    assert _semantic_op_color("aten.mm.default") == "#FF6B6B"
    for op in ("aten.sqrt.default", "aten.gt.Tensor", "aten.lt.Tensor", "aten.logit.default",
               "aten.dot.default", "aten.gamma.default", "aten.comm.default"):
        assert _semantic_op_color(op) == "#8B8B8B", op


def test_kbox_render_uses_full_itemsize_table():
    """kbox_render._BYTES_PER includes extended dtypes such as uint64 and complex128."""
    assert kbox_render._BYTES_PER is ITEMSIZE
    assert kbox_render._BYTES_PER["uint64"] == 8
    assert kbox_render._BYTES_PER["complex128"] == 16


def test_viewer_jsq_prevents_entity_decoding_breakout():
    """Rendered HTML viewer _jsq escapes ampersands before quotes so entities stay literal."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available")
    import torch
    from torch_graph.visualizer import GraphVisualizer

    m = torch.nn.Linear(2, 2)
    gm = torch.fx.symbolic_trace(m)
    html = GraphVisualizer(gm).to_html(title="x")
    start = html.index("function _jsq(")
    end = html.index("\nfunction _nodeLink(", start)
    fn_src = html[start:end]
    probe = fn_src + '\nconsole.log(_jsq("x&quot;),alert(1)//"));\n'
    res = subprocess.run([node_bin, "-e", probe], capture_output=True, text=True, check=True,
                         timeout=60)
    out = res.stdout.strip()
    assert "&amp;quot;" in out
    assert out.startswith("&quot;") and out.endswith("&quot;")


def test_kbox_remote_submit_writes_results_when_remote_init_fails(monkeypatch, tmp_path):
    """If Remote() construction raises, submit still writes results.json with error state."""
    (tmp_path / "manifest.json").write_text(json.dumps({
        "format": kbox_remote.MANIFEST_FORMAT,
        "schema_version": 1,
        "items": [
            {"id": "ok_shape", "min_sm": 80},
            {"id": "too_new", "min_sm": 999},
        ],
    }))
    (tmp_path / "request.json").write_text(json.dumps({
        "items": [
            {"id": "ok_shape", "script": "scripts/ok.py"},
            {"id": "too_new", "script": "scripts/new.py"},
        ]
    }))
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/ok.py").write_text("# dummy")
    (tmp_path / "scripts/new.py").write_text("# dummy")

    rr = pytest.importorskip("kernelbox.remote_run")

    class FailingRemote:
        def __init__(self, *a, **kw):
            raise RuntimeError("connect refused")

    monkeypatch.setattr(rr, "Remote", FailingRemote)
    rc = kbox_remote.submit(tmp_path, boundary="mock", gpu_type="H100")
    assert rc == 2
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["status"] == "failed"
    assert "connect refused" in res["error"]
    assert res["items"][1]["id"] == "too_new"
    assert "999" in res["items"][1]["error"] or "min_sm" in res["items"][1]["error"]


def test_viewer_template_script_blocks_pass_node_check():
    """Rendered viewer HTML <script> blocks pass JS syntax validation cleanly."""
    import re
    import torch
    import torch.nn as nn
    from torch_graph.visualizer import GraphVisualizer

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available")

    class _Tiny(nn.Module):
        def forward(self, x):
            return x + 1.0

    gm = torch.fx.symbolic_trace(_Tiny())
    rendered = GraphVisualizer(gm).to_html()
    blocks = re.findall(r"<script([^>]*)>(.*?)</script>", rendered, flags=re.DOTALL)
    assert blocks
    for attrs, body in blocks:
        cmd = [node_bin, "--check"]
        if 'type="module"' in attrs or "type='module'" in attrs:
            cmd.append("--input-type=module")
        res = subprocess.run(cmd, input=body, capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, f"node --check failed ({attrs}):\n{res.stderr}"
