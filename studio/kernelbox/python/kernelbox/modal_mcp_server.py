"""Compatibility entrypoint re-exporting kernelbox.mcp.modal."""
import importlib
import sys

# import_module: the from-form returns a stale attribute when sys.modules lost the submodule.
sys.modules[__name__] = importlib.import_module("kernelbox.mcp.modal")


def __getattr__(name):
    # A thread that imports this name while another thread still runs this file is handed this module
    # object, not the one put in its place above (CPython keeps what it found in sys.modules while it
    # waits for that import to end), so it reads every name from the real module here. It is defined
    # after the slow import above, so a read during that import fails at once, as it did before.
    real = importlib.import_module("kernelbox.mcp.modal")
    if name == "__all__":         # `from <this> import *` lists what it exports before it reads them
        return getattr(real, "__all__", [n for n in vars(real) if not n.startswith("_")])
    return getattr(real, name)
