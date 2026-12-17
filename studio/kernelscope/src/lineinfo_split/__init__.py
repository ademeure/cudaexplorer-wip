"""lineinfo-split: sub-expression-granularity CUDA/C++ line splitting for precise -lineinfo."""

# rsi_core first where it is installed, so that its import watch sees how each module loaded
# after it was made and rsi_core.identity.code() can name those modules exactly
# (core/rsi_core/_import_watch.py). An image that ships this package without rsi_core (Modal's
# CUDA-tools image, studio/kernelbox/python/kernelbox/remote_cuda/app.py) imports it without.
try:
    import rsi_core  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "rsi_core":
        raise         # rsi_core is there but broken

__version__ = "0.1.0"

# When this process is a child of a sandboxed worker (a normal serve's op under toolbox.op_scope),
# ``KSCOPE_EPH_TOOLBOX`` (toolbox.ENV) is in the environment, and installing the hook at import
# makes every tool this child starts run sandboxed and its reads of a kernel-named file go through the
# sandbox too. Without this a Python child of ours (a tutorial restore, an inline-SASS prestep) would
# compile and read the repo unconfined. It is a no-op when the variable is unset (a normal process) or
# already installed, and it reads nothing but that one variable.
try:  # never let a sandbox-setup error stop the package from importing
    import os as _os
    if _os.environ.get("KSCOPE_EPH_TOOLBOX"):
        from . import toolbox as _toolbox
        _toolbox.install_from_env()
except Exception:
    pass
