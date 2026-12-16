"""An agent copy's ownership (docs/EXPERIMENT_TREE.md section 4.1): the marker file in the copy's
work dir that names its owner and the target it copies, the ``agent_copy`` head that indexes the
marker, and the copies selected from those heads. serve/agent_copy.py makes, lands and names the
copies, and the item store's pack import and the carry-over seed the heads from the markers here.
"""
from __future__ import annotations

import os
from typing import Optional

from . import reading, views
from ..names import _MAX_NAME, _NAME_RE

SEP = "--agent-"
MARKER = "agent_copy.json"
SCHEMA = "kernelscope/agent-copy@1"
MAX_MARKER_BYTES = 64 * 1024


def selected(data_dir, base):
    with reading(data_dir) as db:
        return [row[0] for row in db.execute("SELECT kernel FROM heads WHERE name='agent_copy' "
            "AND json_extract(document,'$.copy_of')=? ORDER BY kernel", (base,))]


def read_marker(workdir: str, name: str) -> Optional[dict]:
    """``{owner, copy_of}`` of target ``name``, or None for an unsafe marker."""
    if not (isinstance(name, str) and name and len(name) <= _MAX_NAME
            and not _NAME_RE.search(name) and SEP in name and workdir):
        return None
    if os.path.islink(os.path.join(workdir, name)):
        return None
    d, _st = views.read_json_stat(os.path.join(workdir, name, MARKER), cap=MAX_MARKER_BYTES)
    if not (isinstance(d, dict) and d.get("schema") == SCHEMA
            and isinstance(d.get("owner"), str)
            and isinstance(d.get("copy_of"), str) and d["copy_of"]):
        return None
    return d


def seed_copies(data_dir: str, workdir: str, names=None) -> None:
    """Promote existing raw markers at admission or for an explicitly imported kernel group."""
    from .. import items
    if names is None:
        try:
            names = os.listdir(workdir)
        except FileNotFoundError:
            return
    for name in sorted(set(names)):
        marker = read_marker(workdir, name)
        if marker is None:
            continue
        expected = {key: marker[key] for key in ('schema', 'owner', 'copy_of')}
        if items.heads.read(data_dir, name, 'agent_copy') == expected:
            continue
        from .buildlock import build_lock
        with build_lock(data_dir, name, blocking=False) as lock:
            if lock.busy:
                raise items.ItemError('kernel_busy', 'an agent copy is being changed while its ownership is indexed')
            with items.heads.preparing(data_dir, (name,)):
                _seed_copy_locked(data_dir, workdir, name)


def _seed_copy_locked(data_dir, workdir, name):
    from .. import items
    # Re-read only after the family and writer guards: the admission scan may precede a delete.
    marker = read_marker(workdir, name)
    if marker is not None and items.heads.alive(data_dir,name):
        with items.heads.update(data_dir, name, 'agent_copy') as document:
            document.clear()
            document.update({key: marker[key] for key in ('schema', 'owner', 'copy_of')})
