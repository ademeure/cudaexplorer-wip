"""What tools/list tells an agent: which tools start a GPU job, the annotations, and a lean schema."""
import asyncio

from kernelbox.mcp import app
from kernelbox.mcp.tools import registry


def listing():
    server = app.create_app()
    return server, {tool.name: tool for tool in asyncio.run(server.list_tools())}


def test_gpu_jobs_say_so_first_and_readers_are_read_only():
    _, tools = listing()
    for name in ("run_cubin", "run_cubin_batch", "submit_cubin_batch", "profile_cubin", "run_harness"):
        assert tools[name].description.startswith("GPU job (costs money on Modal). "), name
        assert tools[name].annotations.readOnlyHint is False
        assert tools[name].annotations.destructiveHint is False
    assert tools["gpu_warm"].description.startswith("GPU job (costs money on Modal) when action boot or set")
    assert not tools["sass_lookup"].description.startswith("GPU job")
    assert tools["gpu_catalog"].annotations.readOnlyHint is True
    assert tools["artifact_delete"].annotations.destructiveHint is True
    # It can delete the blob it returns, and a forced stop cancels running work.
    assert tools["fetch_blob"].annotations.destructiveHint is True
    assert tools["gpu_warm"].annotations.destructiveHint is True
    assert set(registry.GPU_JOBS) | registry.READ_ONLY | registry.DESTRUCTIVE <= set(registry.ORDER)


def test_schemas_leave_out_generated_titles_and_null_defaults():
    _, tools = listing()
    schema = tools["run_cubin"].inputSchema
    assert "title" not in schema["properties"]["kernel_source"]
    assert "default" not in schema["properties"]["kernel_source"]
    assert schema["properties"]["n"]["default"] == 1


def test_unusable_optional_tools_are_unlisted_but_callable():
    server, tools = listing()
    assert "session_end" not in tools and "gpu_lease_prefetch" not in tools
    assert "run_cubin" in tools
    # The call check reads every registered tool, the unlisted ones too.
    assert asyncio.run(server._declared_args("session_end")) == frozenset()
    assert "seconds" in asyncio.run(server._declared_args("gpu_lease_prefetch"))
