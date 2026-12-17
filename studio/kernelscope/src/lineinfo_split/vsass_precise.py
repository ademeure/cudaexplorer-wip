"""The same module as ``kerneltools.vsass_precise``: virtual registers in SASS text live in the library both
apps share (studio/kernelscope/docs/VSASS.md), so KernelScope and kbox run one implementation. This
name stays the module itself, so an import, a monkeypatch or a pickle through it reaches the real one."""
import sys

from kerneltools import vsass_precise as _impl


def __getattr__(name):
    # A thread that imports this name while another thread still runs this file is handed this module
    # object, not the one put in its place below (CPython keeps what it found in sys.modules while it
    # waits for that import to end), so it reads every name from the real module here.
    if name == "__all__":         # `from <this> import *` lists what it exports before it reads them
        return getattr(_impl, "__all__", [n for n in vars(_impl) if not n.startswith("_")])
    return getattr(_impl, name)


sys.modules[__name__] = _impl
