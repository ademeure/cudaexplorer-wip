"""kerneltools.sassedit: the SASS-edit family. Other units import this package's public names only (the
api module, re-exported here; scripts/api_check.py enforces it). The flat modules sass_workflow and
sass_edit_cli are only the command lines' entry points. The GPU
A/B verb ``ab`` lives in KernelBox (kernelbox.sass_ab), which lends it through kerneltools.sass_verbs."""
from kerneltools.sassedit import identity as _identity
_identity.note_early()  # the trees as they were before any module below loads
from kerneltools.sassedit import api as _api  # noqa: E402
from kerneltools.sassedit.api import __all__  # noqa: F401


def __getattr__(name):
    return getattr(_api, name)
