"""The package's data files (``data/*.json``) and the one function that finds them.

The files are the GPU catalog, the measured and published GPU peaks and the generated SASS
timing tables. Every reader and every producer calls :func:`data_path`, inside this package and
outside it (KernelBox's ``kbox climb``, the hosted studio, the ``analysis/sass_pipeline``
producers), so the files can move with the package and no caller has to know where they live.
A missing file raises :class:`DataFileMissing` naming the path, because a package without its
data is a broken install, never a reason to guess.

This module and ``data/`` move into the kerneltools library together (DESIGN step 1b), so the
directory is found beside this file and not through a path that depends on the checkout layout.
"""
from __future__ import annotations

from pathlib import Path

#: The directory that holds the files: ``data/`` beside this module.
DATA_DIR = Path(__file__).resolve().parent / "data"

#: Every data file the package ships. A new table is added here, so a misspelt name refuses
#: instead of resolving to a file that nothing writes.
DATA_FILES = (
    "gpu_catalog.json",
    "latency_table.json",
    "measured_gpu_peaks.json",
    "pair_floors.json",
    "published_gpu_peaks.json",
    "stall_table.json",
    "subpipe_table.json",
)


class DataFileMissing(FileNotFoundError):
    """A data file the package ships is not where the package keeps it."""


def data_path(name: str, *, for_write: bool = False) -> Path:
    """The path of the data file ``name`` (one of :data:`DATA_FILES`).

    A reader gets the path only when the file exists. A producer passes ``for_write=True``, which
    needs only the directory, so a regenerated table always lands where the readers look."""
    if name not in DATA_FILES:
        raise ValueError(f"{name!r} is not one of the package's data files {list(DATA_FILES)}; "
                         "a new file is added to data_files.DATA_FILES first")
    path = DATA_DIR / name
    if for_write:
        if not DATA_DIR.is_dir():
            raise DataFileMissing(f"the package's data directory {DATA_DIR} is missing, so "
                                  f"{name} has nowhere to go")
        return path
    if not path.is_file():
        raise DataFileMissing(f"the package's data file {path} is missing (a broken install, "
                              "or a move that left it behind)")
    return path
