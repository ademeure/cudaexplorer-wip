"""The SASS workflow's command line, run as ``python -m kerneltools.sass_workflow <verb>`` or by its
path. The verbs live in kerneltools.sassedit (``sassedit.cli``); KernelScope's ktime runs this module
as a child process (``batch``), and the workflow pool calls ``sassedit.cli`` itself.

``run_batch_plan`` stays importable here because it is a declared surface that callers
reach and tests monkeypatch as ``sass_workflow.run_batch_plan``."""
import sys
from pathlib import Path

# Preserve execution by path from the original QuickRunCUDA entry point.
if __package__ in (None, ""):
    parent = str(Path(__file__).resolve().parents[1])
    if parent not in sys.path:
        sys.path.insert(0, parent)

from kerneltools.sassedit.cli import run_batch_plan  # noqa: E402,F401

if __name__ == "__main__":
    from kerneltools.sassedit.cli import command_line
    raise SystemExit(command_line(sys.argv[1:]))
