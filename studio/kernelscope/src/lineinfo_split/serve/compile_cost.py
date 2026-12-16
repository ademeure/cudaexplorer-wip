"""What a kernel's last build cost, kept beside the kernel as ``<workdir>/<name>/compile_cost.json``: the
longest single compile, in seconds. A busy box reads it to tell a heavy kernel from a light one before it
builds (box_level.shed), which nothing else knows without reading the kernel's whole artifact. It is written
after a build that compiled, 0 when NVRTC did the compiling, so a failed or cancelled build leaves the last
whole build's record, and a kernel with no record is light. A build that failed for want of memory writes one
too, as heavy (:func:`note`), or a kernel whose builds all failed so would read light and start its next build
on a very busy box under a limit it cannot fit."""
from __future__ import annotations

import json
import os
import stat
from typing import Optional

from rsi_core import io as _rio

from .. import box_level
from .validate import _artifact_dir

FILE = "compile_cost.json"


def last_s(workdir: str, name: str) -> Optional[float]:
    """The longest compile of ``name``'s last build, or None when there is no record that reads. The file
    is in the person's own tree, so it is opened without following a link and without waiting on one that
    is no regular file."""
    try:
        directory, refused = _artifact_dir(workdir, name, create=False)
        if refused:
            return None
        fd = os.open(os.path.join(directory, FILE), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            seconds = json.loads(os.read(fd, 4096))["compile_s"]
        finally:
            os.close(fd)
        return float(seconds) if isinstance(seconds, (int, float)) and seconds >= 0 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def note(workdir: str, name: str, heavy: bool = False) -> None:
    """Record this op's longest compile for ``name``, after a build that compiled, or with ``heavy`` after one
    that failed for want of memory (box_level.needed_more_memory), as over the heavy mark whatever its compiles
    took, until a build that compiles writes its real time. A record that cannot be written is not a build's
    failure. A serve no front tells a level never reads the record, so it writes none."""
    if box_level.current() is None:
        return
    seconds = box_level.longest_compile_s()
    if heavy:
        seconds = max(seconds, box_level.HEAVY_COMPILE_S + 1)
    try:
        directory, refused = _artifact_dir(workdir, name, create=False)
        if refused or not os.path.isdir(directory):
            return
        _rio.atomic_write_bytes(os.path.join(directory, FILE),
                                json.dumps({"compile_s": round(seconds, 1)}).encode(),
                                fsync=False)
    except (OSError, ValueError):
        pass
