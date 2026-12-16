"""``studio/kernelbox/python/kernelbox/sass_workflow.py <verb>``: the SASS workflow run by its path.

The workflow moved to kerneltools.sass_workflow in KERNELTOOLS step 1b. This file stays as
KernelBox's entry for the path, which the project guides a KernelBox process writes name, and which
guides written before the move name too. It imports the kernelbox package, which lends the editor
KernelBox's own verbs (``ab``), then runs the moved module as ``__main__``. ``python -m
kernelbox.sass_workflow`` reaches the same module through kernelbox/_moved.py instead, and an
import of ``kernelbox.sass_workflow`` gets the moved module itself, never this file."""
import os
import runpy
import sys

if __name__ == "__main__":
    if __package__ in (None, ""):
        # run by its path: Python put this file's folder, the kernelbox package directory, first on
        # sys.path, where its sub-packages would shadow top-level ones (kernelbox/mcp hides the MCP
        # SDK that rsi_core.mcp imports, so `ab --remote` failed). So that entry goes, and this
        # package's root and the kerneltools library beside it go on sys.path instead.
        _here = os.path.dirname(os.path.realpath(__file__))
        sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.curdir) != _here]
        for _p in (os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(_here))),
                                "kerneltools", "python"), os.path.dirname(_here)):
            if os.path.isdir(_p) and _p not in sys.path:
                sys.path.insert(0, _p)
    import kernelbox  # noqa: F401  (lends the editor KernelBox's verbs and this entry)

    runpy.run_module("kerneltools.sass_workflow", run_name="__main__")
