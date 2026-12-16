"""The timer phase dither lives in :mod:`kerneltools.phase_dither`, which KernelScope's serve shares.

This name is that very module, not a copy: a test that patches ``kernelbox.phase_dither.dither_cubin``
patches what ``prepare`` calls."""
import sys

from kerneltools import phase_dither as _pd


def __getattr__(name):
    # A thread that imports this name while another thread still runs this file is handed this module
    # object, not the one put in its place below (CPython keeps what it found in sys.modules while it
    # waits for that import to end), so it reads every name from the real module here.
    if name == "__all__":         # `from <this> import *` lists what it exports before it reads them
        return getattr(_pd, "__all__", [n for n in vars(_pd) if not n.startswith("_")])
    return getattr(_pd, name)


sys.modules[__name__] = _pd
