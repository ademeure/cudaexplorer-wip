"""The KernelBox MCP server: ``app.create_app`` over one ``state.ServerState``,
the tools in ``tools/``. Importing it imports nothing; the public names load
on first use."""

__all__ = ("create_app", "Settings", "ServerState", "main")


def __getattr__(name):
    module = {"create_app": "app", "Settings": "settings",
              "ServerState": "state", "main": "cli"}.get(name)
    if module is not None:
        import importlib
        return getattr(importlib.import_module(f"kernelbox.mcp.{module}"), name)
    raise AttributeError(f"module 'kernelbox.mcp' has no attribute {name!r}")
