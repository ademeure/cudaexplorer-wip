"""One KernelBox MCP server setting (a ``kernelbox.mcp.settings`` FIELDS row) read from the
environment, for modules that import before, or without, the server's settings module."""


def setting(field, default):
    """One ``kernelbox.mcp.settings`` FIELDS row read from the environment now; ``default`` only
    where that module does not import."""
    try:
        from .mcp.settings import env_value
    except ImportError:
        return default
    return env_value(field)
