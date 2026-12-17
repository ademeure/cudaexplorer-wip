"""Whether a copy of a shipped demo or tutorial differs from its original. This is never build freshness.

A copy differs when its built source is not today's shipped text, whether the person edited it or a release
shipped a newer text (the maintainer 10-28: the page says only that it differs). Restore original builds today's text, so
nothing needs the text the copy started from. Reading the catalog never writes or rebuilds anything.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

TRACKED_DIR = str(Path(__file__).resolve().parents[3] / "demos" / "inline_sass")
ARTIFACT_READ_MAX = 16 * 1024 * 1024
# up to this many rows, decorate reads each row's own shipped files rather than globbing them all
NAMED_ROWS = 16


def source_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shipped_sources(tracked_dir=None, names=None) -> dict:
    """Each shipped demo's and tutorial's text by name (a tutorial wins a shared name), or with ``names``
    only those names'. A Run's staleness gate decorates one kernel, and reading every shipped file took
    about 5 ms of the Run's wait in a serve under a press (0.2 ms on an idle box)."""
    if names is None:
        names = [p.stem for p in Path(tracked_dir or TRACKED_DIR).glob("*.cu")]
        if tracked_dir is None:
            from ..tutorial_bundle import TUTORIAL_DIR
            names += [p.stem for p in Path(TUTORIAL_DIR).glob("*/*.cu") if p.stem == p.parent.name]
    return {n: r for n in dict.fromkeys(names) if (r := _shipped(n, tracked_dir)) is not None}


def _shipped(name, tracked_dir=None):
    """The shipped text of ``name``: ``<tracked>/<name>.cu`` as a demo, else (with no private ``tracked_dir``)
    ``<tutorials>/<name>/<name>.cu`` as a tutorial, which wins when both exist."""
    if not isinstance(name, str) or name in ("", ".", "..") or os.sep in name or "\0" in name:
        return None
    places = [("demo", Path(tracked_dir or TRACKED_DIR) / (name + ".cu"))]
    if tracked_dir is None:
        from ..tutorial_bundle import TUTORIAL_DIR
        places.append(("tutorial", Path(TUTORIAL_DIR) / name / (name + ".cu")))
    found = None
    for kind, path in places:
        try:
            found = {"kind": kind, "source": path.read_text(encoding="utf-8")}
        except (FileNotFoundError, NotADirectoryError):
            pass
    return found


def tracked_demos(tracked_dir=None) -> dict:
    return {n: source_sha256(r["source"]) for n, r in shipped_sources(tracked_dir).items()}


def artifact(data_dir: str, name: str, *, limit=ARTIFACT_READ_MAX) -> dict:
    if not name or os.path.basename(name) != name:
        return {}
    from .. import items, versions
    try:
        p = versions.artifact_path(data_dir, name)
        if os.path.islink(p) or not os.path.realpath(p).startswith(os.path.realpath(data_dir) + os.sep):
            return {}
        if limit is not None and items.payload_exceeds(p, limit):
            return {}
        a = json.loads(items.read_payload(p))
        return a if isinstance(a, dict) else {}
    except (OSError, ValueError):
        return {}


def decorate(data_dir: str, rows: Iterable[dict], tracked_dir=None) -> None:
    rows = list(rows)
    # a Run's gate decorates one or two rows; a catalog's hundreds read faster through one glob
    names = [str(row.get("file", ""))[:-5] for row in rows] if len(rows) <= NAMED_ROWS else None
    shipped = shipped_sources(tracked_dir, names=names)
    for row in rows:
        name = str(row.get("file", ""))[:-5]
        now = shipped.get(name)
        if now is None:
            continue
        have = row.get("source_sha256")
        if not have:
            src = artifact(data_dir, name).get("orig_source")
            have = source_sha256(src) if isinstance(src, str) else None
        row["demo"] = {"kind": now["kind"], "differs": bool(have and have != source_sha256(now["source"]))}
