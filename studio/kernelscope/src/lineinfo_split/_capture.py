"""Reach ``kscope_capture.bundle`` and ``kscope_capture.launch_schema``, the
import-bundle and import-launch validators.

The validator lives in this unit's own ``capture/`` package
(docs/IMPORT_BINARY.md §3), which the capture client installs on its own,
wherever the DSL runs.  The serve uses the same code.  An environment that
installed it (``pip install -e studio/kernelscope/capture``) imports it
directly.  Otherwise this finds the in-unit sibling ``../../capture`` of
this package and loads the package from there by its location, leaving
``sys.path`` alone.  Same unit, so no cross-repo edge (scripts/api_check.py
PATH-HACK names only other units).

A process's ``sys.path`` must not grow after it starts: a person's warm
parent forks their workers only while the serve's ``sys.path`` holds nothing
the parent lacks (serve/zygote.py:Zygote._path_ok), and refusing retires it
for good. A person's first read of an imported kernel used to add
``capture/`` here, so every later worker of theirs was refused
(``personal_warm_worker_unavailable``).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading

_LOAD_LOCK = threading.Lock()


def bundle_module():
    """The ``kscope_capture.bundle`` module, or ImportError in words."""
    try:
        from kscope_capture import bundle
        return bundle
    except ImportError:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    cap = os.path.normpath(os.path.join(here, "..", "..", "capture"))
    if not os.path.isfile(os.path.join(cap, "kscope_capture", "bundle.py")):
        raise ImportError(
            "kscope_capture is not installed and the in-unit copy is not at "
            f"{cap}: pip install -e studio/kernelscope/capture")
    with _LOAD_LOCK:
        if "kscope_capture" not in sys.modules:
            pkg = os.path.join(cap, "kscope_capture")
            spec = importlib.util.spec_from_file_location(
                "kscope_capture", os.path.join(pkg, "__init__.py"),
                submodule_search_locations=[pkg])
            module = importlib.util.module_from_spec(spec)
            sys.modules["kscope_capture"] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop("kscope_capture", None)
                raise
    from kscope_capture import bundle
    return bundle


def launch_schema_module():
    """The ``kscope_capture.launch_schema`` module (the ``import-launch@1``
    validator, docs/IMPORT_BINARY.md §8.3), found the same way."""
    bundle_module()
    from kscope_capture import launch_schema
    return launch_schema


def load_module():
    """The ``kscope_capture.load`` module (the ``kscope-load@1`` load entry and the code identity
    the loader checks, capture/README.md), found the same way."""
    bundle_module()
    from kscope_capture import load
    return load
