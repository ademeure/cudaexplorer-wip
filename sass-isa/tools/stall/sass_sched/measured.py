"""Where the smmodel measured data lives: ``measured/tools/smmodel/data`` of the checkout.

No schedule reads this data. The sassedit verifier names the directory as one of the trees its identity
covers (kerneltools.sassedit.identity, root "measured"), so the directory keeps its resolver here. It held
the measured-first floor overlay (``SASS_SCHED_MEASURED``) until that research option was removed on
2026-11-22.

``$SASS_SCHED_SMMODEL_DATA`` overrides the walk up from this file. A directory counts only when it holds a
``pipe_floors_<arch>.json`` or ``uniform_floors_<arch>.json``, and the answer is an absolute, symlink-free
path, so a cached answer never moves with the working directory. reset_caches() starts a new resolution.
"""

import glob
import os
import sys
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
SMMODEL_DATA_ENV = "SASS_SCHED_SMMODEL_DATA"
_SMMODEL_REL = ("measured", "tools", "smmodel", "data")
# a directory only PROVES it is the smmodel data dir by holding the artifacts
_SMMODEL_PROOF_GLOBS = ("pipe_floors_*.json", "uniform_floors_*.json")


def _proves_smmodel_data(d):
    """A directory is the smmodel data dir only if it holds the artifacts."""
    return any(glob.glob(os.path.join(d, g)) for g in _SMMODEL_PROOF_GLOBS)


def resolve_smmodel_data_dir():
    """Env override, else a walk up the checkout: an absolute, realpath'd directory
    or None (cached paths must not move with the CWD)."""
    env = os.environ.get(SMMODEL_DATA_ENV)
    if env:
        # an explicit override that points nowhere never falls back
        return os.path.realpath(env) if _proves_smmodel_data(env) else None
    d = _HERE
    for _ in range(7):
        d = os.path.dirname(d)
        if not d or d == os.path.dirname(d):
            break
        cand = os.path.join(d, *_SMMODEL_REL)
        if _proves_smmodel_data(cand):
            if os.environ.get("RESOLVER_DEBUG"):
                sys.stderr.write(
                    "[sass_sched.measured] smmodel walk-up -> %s\n" % cand)
            return os.path.realpath(cand)
    return None


def _no_data_dir_msg():
    env = os.environ.get(SMMODEL_DATA_ENV)
    if env:
        return ("%s=%r holds no %s — point it at the smmodel data directory "
                "(measured/tools/smmodel/data in the checkout)"
                % (SMMODEL_DATA_ENV, env, " / ".join(_SMMODEL_PROOF_GLOBS)))
    return ("smmodel floor data not found: no measured/tools/smmodel/data holding "
            "%s in any parent of %s — set $%s or run from the "
            "CUDA Explorer checkout"
            % (" / ".join(_SMMODEL_PROOF_GLOBS), _HERE, SMMODEL_DATA_ENV))


class _DataDir:
    """One resolution of the data directory, made on first use. reset_caches() replaces the module's
    owner, so a resolution still in flight lands in the old one and never undoes the reset."""

    def __init__(self):
        self._directory = None
        self._resolved = False
        self._lock = threading.Lock()

    def get(self):
        with self._lock:
            if not self._resolved:
                self._directory = resolve_smmodel_data_dir()
                self._resolved = True
            if self._directory is None:
                raise FileNotFoundError(_no_data_dir_msg())
            return self._directory


_DEFAULT = _DataDir()


def smmodel_data_dir():
    """The measured data directory; FileNotFoundError when there is none."""
    return _DEFAULT.get()


def reset_caches():
    """Resolve the directory again on the next call, without changing a resolution in flight."""
    global _DEFAULT
    _DEFAULT = _DataDir()
