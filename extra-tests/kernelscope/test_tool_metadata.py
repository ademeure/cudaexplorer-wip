"""What KernelScope's tools/list tells an agent about GPU jobs, and which menu lists what."""
import pytest

from lineinfo_split.serve import gpu_ops, mcp_binding


@pytest.fixture
def gpu_server(monkeypatch):
    from rsi_core import serve_mode
    monkeypatch.setattr(serve_mode, "cpu_only", lambda: False)


def test_every_gpu_job_is_gpu_work_for_the_serve():
    gpu = gpu_ops.GPU_OPS | gpu_ops.BODY_OPS | set(gpu_ops.MCP_NAMED_OPS)
    assert set(mcp_binding.GPU_JOBS) <= gpu
    assert not mcp_binding.READ_ONLY & (gpu | mcp_binding.DESTRUCTIVE)


def test_a_gpu_job_says_so_first(gpu_server):
    tool = {"name": "run", "description": "run it", "inputSchema": {}}
    out = mcp_binding.advertised(tool)
    assert out["description"] == "GPU job (costs money on Modal) unless dry_run. run it"
    assert out["annotations"] == {"readOnlyHint": False}
    assert tool["description"] == "run it"


def test_readers_are_read_only_and_others_unannotated(gpu_server):
    reader = mcp_binding.advertised({"name": "sass_diff", "description": "d", "inputSchema": {}})
    assert reader["annotations"]["readOnlyHint"] is True and reader["description"] == "d"
    other = {"name": "kernel_new", "description": "d", "inputSchema": {}}
    assert mcp_binding.advertised(other) is other


def test_cpu_only_serve_names_no_gpu_job(monkeypatch):
    from rsi_core import serve_mode
    monkeypatch.setattr(serve_mode, "cpu_only", lambda: True)
    out = mcp_binding.advertised({"name": "ktime", "description": "d", "inputSchema": {}})
    assert out["description"] == "d"


def test_default_menu_lists_the_tools_the_instructions_name():
    assert "sass_banks" in mcp_binding.DEFAULT_MENU


@pytest.mark.parametrize("offered", [True, False])
def test_default_menu_lists_compileiq_where_it_can_run(monkeypatch, offered):
    monkeypatch.setattr(mcp_binding, "_COMPILEIQ_LISTED", offered)
    menu = mcp_binding.default_menu()
    assert (set(mcp_binding.COMPILEIQ_TOOLS) <= set(menu)) is offered
    catalog = {t["name"] for t in mcp_binding.tool_catalog()}
    assert set(mcp_binding.COMPILEIQ_TOOLS) <= catalog, "every CompileIQ tool stays callable"


def test_an_unconditional_gpu_job_has_no_opt_out_in_cx():
    # A tool whose note has no "when" must start a GPU job however it is called, as cx.py sees it.
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("cx", Path(__file__).resolve().parents[2] / "cx.py")
    cx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cx)
    opt_outs = {"dry_run": True, "plan_only": True, "check": True}
    always = [name for name, when in mcp_binding.GPU_JOBS.items() if when is None]
    assert [name for name in always if not cx.gpu_call("studio", name, opt_outs)] == []
