"""``python -m kernelbox.sassedit <verb>``: ``kbox sass <verb>`` without the kbox binary.

The editor moved to kerneltools.sassedit. This KernelBox entry stays so that the command keeps
KernelBox's own verbs, such as ``ab``: runpy imports the kernelbox package before this file, which
lends them to the editor. It then runs the hook that ``kernelbox/_moved.py`` ENTRY_HOOKS names for
it (none today) and the editor's command line."""
import sys

from kernelbox import _moved

_moved.run_hook("kernelbox.sassedit")
from kerneltools.sassedit import cli_main  # noqa: E402

raise SystemExit(cli_main(sys.argv[1:]))
