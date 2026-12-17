"""docs/TORCH_GRAPH_TO_KERNELBOX.md section 5 runs as written, CPU or GPU.

The recipe once passed ``(x,)`` to capture_aten_graphs, whose inputs are
``*args``, so it raised TypeError; it also left out record_real_tensors, so
the dump held synthetic parameters. It used `.cuda()`, which a CPU or
hosted-GPU user does not have; it now picks the device, so this test runs it
unedited. Its export/edit/install step once failed on the then-required
``skip_weight_stubs``.
"""
import inspect
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import h5py
import pytest

DOC = Path(__file__).resolve().parents[2] / "torchgraph" / "docs" / "TORCH_GRAPH_TO_KERNELBOX.md"


def _section5_snippets() -> list[str]:
    text = DOC.read_text()
    sec = text[text.index("## 5. End-to-end worked example"):
               text.index("### 5.1 ")]
    return re.findall(r"```python\n(.*?)```", sec, re.S)


def _section5_snippet() -> str:
    return _section5_snippets()[0]


def test_the_section5_recipe_captures_real_tensors(tmp_path, monkeypatch):
    code = _section5_snippet()
    assert ".cuda()" not in code and 'device="cuda"' not in code, \
        "the recipe must run on a machine with no CUDA GPU"
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "capture.py"      # a real file: dynamo reads source
    script.write_text(code)
    ns = runpy.run_path(str(script))
    assert ns["paths"], "generate_all wrote no scripts"
    # the `kbox iterate <script>` the doc runs next names a script it wrote
    named = re.findall(r"kbox iterate (mlp_kbox/\S+\.py)", DOC.read_text())
    assert named and set(named) <= {str(p) for p in ns["paths"]}, (
        named, ns["paths"])
    weight = ns["model"].fc1.weight.detach().cpu().numpy()
    found = []
    with h5py.File(tmp_path / "mlp.h5", "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.shape == weight.shape:
                found.append(obj[()])
        f.visititems(visit)
    assert any((a == weight).all() for a in found), \
        "the dump does not hold the model's real fc1.weight"


def test_skip_weight_stubs_defaults_to_a_standalone_file():
    from torch_graph.export import export_aten_program
    param = inspect.signature(export_aten_program).parameters["skip_weight_stubs"]
    assert param.default is False


def test_the_section5_export_and_install_step_runs_as_written(tmp_path):
    """The capture block, then the export/install block, unedited, in a
    subprocess: importing auto_install patches torch.compile for good."""
    blocks = _section5_snippets()
    assert len(blocks) >= 2 and "install_from_file" in blocks[1], blocks
    assert "skip_weight_stubs" not in blocks[1], "the default must suffice"
    script = tmp_path / "capture.py"
    # the capture already ran a backward: clear its grads, so a grad after
    # the block comes from the block's own backward; install_from_file sets
    # an instance `forward`, which a no-op would not
    script.write_text(blocks[0] + "\nref = model(x).detach()\n"
                      "model.zero_grad(set_to_none=True)\n"
                      "assert 'forward' not in vars(model)\n" + blocks[1]
                      + "\nimport torch\n"
                      "assert 'forward' in vars(model), 'nothing was installed'\n"
                      "assert torch.allclose(model(x), ref, atol=1e-5)\n"
                      "assert model.fc1.weight.grad is not None\n"
                      "print('RECIPE_OK')\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join(
                   [str(DOC.parents[1])] + [p for p in os.environ.get(
                       "PYTHONPATH", "").split(os.pathsep) if p]))
    run = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and "RECIPE_OK" in run.stdout, \
        run.stdout[-2000:] + run.stderr[-4000:]
    assert (tmp_path / "mlp_aten.py").is_file()
    assert (tmp_path / "mlp_aten.meta").is_file()
    check = subprocess.run([sys.executable, "mlp_aten.py", "--cpu"],
                           cwd=tmp_path, env=env, capture_output=True,
                           text=True, timeout=300)
    assert check.returncode == 0, check.stdout[-2000:] + check.stderr[-2000:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def _section51() -> str:
    text = DOC.read_text()
    start = text.index("### 5.1 ")
    nxt = text.find("\n## ", start)
    return text[start:nxt if nxt > 0 else len(text)]


def test_section51_states_the_client_token_format_itself():
    """§5.1 sent the reader to MCP_AUTH.md (server-side;
    it never names KBOX_MCP_TOKEN_FILE) for the token-file format."""
    sec = _section51()
    assert "`KBOX_MCP_TOKEN_FILE` to a file holding the raw token on one line (chmod 600)" in sec
    assert "`KBOX_MCP_TOKEN` to the token itself" in sec
    assert "For operators only: [MCP_AUTH.md]" in sec
    # a named boundary never reads KBOX_MCP_TOKEN (rsi_core.mcp.resolve_agent)
    assert "`KBOX_MCP_TOKEN` is ignored there" in sec
    # both are client variables of the code the client runs
    mcp = pytest.importorskip("rsi_core.mcp")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tf = Path(td) / "tok.txt"
        tf.write_text("file-tok-123\n")
        tf.chmod(0o600)                     # rsi_core.secrets refuses a token file others can read
        old_env = dict(os.environ)
        for k in ("KBOX_MCP_URL", "KBOX_MCP_BOUNDARY", "KBOX_MCP_BOUNDARIES", "KBOX_MCP_TOKEN", "KBOX_MCP_TOKEN_FILE"):
            os.environ.pop(k, None)
        try:
            os.environ["KBOX_MCP_URL"] = "http://127.0.0.1:19999/mcp"
            os.environ["KBOX_MCP_DISCOVER"] = "0"
            os.environ["KBOX_MCP_TOKEN_FILE"] = str(tf)
            assert mcp.resolve_agent()[0] == "file-tok-123"
            os.environ["KBOX_MCP_TOKEN"] = "raw-tok-456"
            assert mcp.resolve_agent()[0] == "raw-tok-456"
        finally:
            os.environ.clear()
            os.environ.update(old_env)


def test_extract_modify_run_is_consistent_with_agents_md():
    """It said `python` but its TL;DR ran `python3`, and its cache rule
    said `rm -rf` where AGENTS.md says move the cache aside."""
    emr = (DOC.parent / "EXTRACT_MODIFY_RUN.md").read_text()
    assert "Examples use `python`" in emr
    assert not re.search(r"^python3 ", emr, re.M)
    assert "rm -rf .torch_graph_cache" not in emr
    assert "mv .torch_graph_cache" in emr
    agents = (DOC.parents[1] / "AGENTS.md").read_text()
    assert "move `.torch_graph_cache/` aside" in agents
