"""``python -m torch_graph`` top-level dispatch UX (help / no-args / explain).

These run the module in a subprocess. ``python -m`` imports the torch_graph
package (and therefore torch) before ``__main__`` dispatches, so these paths
cost one package import; they must not import any subcommand module beyond
that, and they must exit with the documented codes and text.
"""
import subprocess
import sys
from pathlib import Path

_TORCHGRAPH_DIR = Path(__file__).resolve().parents[2] / "torchgraph"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "torch_graph", *args],
        # a failure cap, not an expectation: `python -m torch_graph` imports
        # torch first, which can take over 60 s on a loaded machine
        cwd=_TORCHGRAPH_DIR, capture_output=True, text=True, timeout=300,
    )


def test_top_level_help_lists_subcommands():
    res = _run("--help")
    assert res.returncode == 0
    for sub in ("install", "dump", "kbox"):
        assert sub in res.stdout


def test_no_args_prints_overview_and_fails():
    res = _run()
    assert res.returncode == 2
    assert "install" in res.stderr


def test_explain_points_to_python_api():
    res = _run("explain")
    assert res.returncode == 1
    assert "torch_graph.explain()" in res.stderr


def test_a_missing_script_is_one_line_for_the_default_and_dump(monkeypatch, capsys):
    """The default extractor and `dump` printed a traceback ending in
    FileNotFoundError, while `install` and `kbox` print one line."""
    import pytest
    from torch_graph import auto, op_dump
    monkeypatch.setattr(sys, "argv", ["torch_graph", "/no/such.py"])
    with pytest.raises(SystemExit) as ei:
        auto.main()
    assert ei.value.code == 1
    assert capsys.readouterr().err.strip() == "Error: /no/such.py not found"
    with pytest.raises(SystemExit) as ei:
        op_dump.dump_cli(["/no/such.py"])
    assert ei.value.code == 1
    assert capsys.readouterr().err.strip() == "Error: /no/such.py not found"
    # --class with a missing .py FILE is still refused in one line
    monkeypatch.setattr(sys, "argv", ["torch_graph", "/no/such.py", "--class", "M"])
    with pytest.raises(SystemExit) as ei:
        auto.main()
    assert ei.value.code == 1


def test_class_mode_still_takes_a_dotted_module_path(monkeypatch):
    """`--class` imports a dotted module path ("nanogpt.model"); the
    missing-file check must not refuse it as "not found"."""
    from torch_graph import auto
    seen = {}
    monkeypatch.setattr(auto, "extract_from_module",
                        lambda path, **kw: seen.update(path=path, **kw))
    monkeypatch.setattr(sys, "argv", ["torch_graph", "json.decoder",
                                      "--class", "JSONDecoder"])
    auto.main()
    assert seen["path"] == "json.decoder"
    assert seen["model_class_name"] == "JSONDecoder"
