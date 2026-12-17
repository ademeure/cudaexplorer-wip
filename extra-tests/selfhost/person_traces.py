"""What a box keeps that names one person (studio/cloud/docs/PERSON_DATA.md): the test helper that finds it.

A person is named on disk by their id (``p`` and 12 base-32 letters) and by their username, and by nothing else: the
door's records hold one or both, and the serve keeps every file of theirs under a directory named by the id. So a
walk that looks for either name, in every path and in every file's bytes, finds all of it, whatever new kind of file a
later change adds. Links are read as links and never followed.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


def traces(roots, pid: str, username: "str | None" = None, max_bytes: int = 64 << 20) -> "list[str]":
    """Each path under ``roots`` whose name, link target or bytes hold ``pid`` or ``username``, as
    ``<root's name>/<path under it>``, sorted. A file past ``max_bytes`` counts as a trace, unread."""
    names = [pid] + ([username, username.lower()] if username else [])
    needles = [n.encode() for n in names]
    found = []
    for root in map(Path, roots):
        if not root.exists():
            continue
        for top, dirs, files in os.walk(root, followlinks=False):
            for name in dirs + files:
                path = Path(top, name)
                rel = f"{root.name}/{path.relative_to(root)}"
                try:
                    if any(n in name for n in names):
                        found.append(rel)
                    elif path.is_symlink():
                        if any(n in os.readlink(path) for n in names):
                            found.append(rel)
                    elif path.is_file():
                        size = path.stat().st_size
                        if size > max_bytes or any(n in path.read_bytes() for n in needles):
                            found.append(rel)
                except FileNotFoundError:
                    pass                               # removed while the walk ran: it holds nothing now
    return sorted(found)


def digest(root) -> "dict[str, str]":
    """Every path under ``root`` with the sha256 of its bytes (a file), its link target (a link) or "dir", so two
    digests are equal exactly when the tree is byte-identical."""
    root, out = Path(root), {}
    for top, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(top, name)
            rel = str(path.relative_to(root))
            if path.is_symlink():
                out[rel] = "link:" + os.readlink(path)
            elif path.is_dir():
                out[rel] = "dir"
            else:
                out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out
