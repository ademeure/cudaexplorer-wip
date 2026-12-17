"""kerneltools: the library that KernelBox and KernelScope both import.

It holds the SASS editor, the SASS workflow and its worker pool, seed patterns and quantize, the
GPU catalog and GPU state, the A/B verdict, the launch limits, and phased timing's settings,
results and interval statistics with the power numbers both apps read. Both apps import it, and it
imports neither of them, so it sits below the apps and above the engines (sass-isa, cuda-edit and
rsi_core). api-check's LAYER and APP-SPAWN rules and studio/kerneltools/tests/test_headless.py hold
it to that, and studio/kerneltools/AGENTS.md is the guide.

Importing the package loads nothing but rsi_core, where it is installed: it loads no library,
reads no environment variable and resolves no path, so a caller pays only for the modules it
imports.
"""

# rsi_core first where it is installed, so that its import watch sees how each module loaded
# after it was made and rsi_core.identity.code() can name those modules exactly
# (core/rsi_core/_import_watch.py). An image that ships this package without rsi_core imports
# it without.
try:
    import rsi_core  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "rsi_core":
        raise         # rsi_core is there but broken
