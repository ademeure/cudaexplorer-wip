#!/usr/bin/env python3
"""The CUDA toolkit this checkout's tests and tools run, as rsi_core.toolkit resolves it: one line
naming nvcc, ptxas and nvdisasm (the ISA oracle) with their versions and paths, then one WARNING
line when this shell's PATH runs other compile tools. A shell started before a toolkit move keeps
the old release first on PATH, so a command run by hand from that shell would use it. Run it at the
start of a session:

    python3 scripts/toolkit_check.py
"""
from rsi_core import toolkit   # scripts/rsi_core -> ../core/rsi_core

line, warning = toolkit.report()
print(line)
if warning:
    print(f"WARNING: {warning}")
