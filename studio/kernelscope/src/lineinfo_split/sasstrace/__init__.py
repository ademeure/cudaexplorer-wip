"""SASS Trace: every destination write of every SASS instruction for a chosen warp range, recorded into
per-warp rings in global memory (docs/SASS_TRACE.md, whose Engine line maps the modules). Whatever ktime has
that is generic is imported, never copied."""


from ._native import LibraryError  # re-exported so sibling lineinfo_split modules avoid _native


def native_library():
    """libtracedec, checked against this checkout's crate and Python twins, for the units that ship and check
    it (docs/PUBLIC_API.md). Raises LibraryError, naming why it cannot run and the command that fixes it, as
    sasstrace's first native decode or guard scan would. The loader is imported here, not with the package."""
    from ._native import library
    return library()


def open_native_path(path: str):
    """Validate and open ``libtracedec`` at ``path``, returning ``(lib, why)`` for sibling loaders."""
    from ._native import _load
    return _load(path)
