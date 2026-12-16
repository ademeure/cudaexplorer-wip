"""rsi_core: the small shared foundation every unit may import.
Standard library only; nothing is resolved or read at import time.

Importing it starts the import watch (``_import_watch``), which records which bytecode file each
later import ran, so that ``identity.code()`` can tell when a module ran bytecode older than its
source although a fresh bytecode file has been written since."""

from . import _import_watch  # noqa: F401  (its one effect: wrapping SourceLoader.get_code)

__version__ = "0.1.0"

__all__ = ["paths", "io", "arches", "ctrl", "sass_text", "proc", "env", "mcp",
           "target_arch", "names"]
