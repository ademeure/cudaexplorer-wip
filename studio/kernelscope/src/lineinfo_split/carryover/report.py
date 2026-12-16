"""What a carry-over found and did: counts per kind in the old store and in the new one, every
path it did not carry and why, and what it left out by rule (derived and operational files).

A reader checks a carry-over by comparing ``old`` with ``new`` kind by kind and reading
``not_carried``: nothing the old store held is missing from both. Each kind counts records a
reader answers with (runs, picker rows, events), never the rows of an old view file, because the
item store has no view files and a count of 0 there would read as lost data.
"""
from __future__ import annotations

import collections
import time
from typing import Dict, List

SCHEMA = "lineinfo-split/carryover-report@1"


class Report:
    """The carry-over's running account; :meth:`doc` is its JSON form."""

    def __init__(self, old_data: str, old_work: str, new_data: str, new_work: str):
        self.started = time.time()
        self.pair = {"from": {"data": old_data, "work": old_work},
                     "to": {"data": new_data, "work": new_work}}
        self.old: Dict[str, int] = collections.Counter()
        self.new: Dict[str, int] = collections.Counter()
        self.files: Dict[str, int] = collections.Counter()
        self.not_carried: List[dict] = []
        self.left_out: Dict[str, int] = collections.Counter()
        self.notes: List[str] = []

    def saw(self, kind: str, n: int = 1) -> None:
        """Count ``n`` records of ``kind`` in the old store."""
        self.old[kind] += n

    def skip(self, path: str, reason: str) -> None:
        """Something of the old store that is not in the new one, with why."""
        self.not_carried.append({"path": path, "reason": reason})

    def objects(self, rows: list, kind: str, where: str) -> list:
        """The rows that are JSON objects. Each other row still counts as a ``kind`` of the old
        store and is reported not carried, so a malformed row reads as lost."""
        for n, row in enumerate(rows):
            if not isinstance(row, dict):
                self.saw(kind)
                self.skip(f"{where} row {n}", f"a {kind} row that is not a JSON object")
        return [r for r in rows if isinstance(r, dict)]

    def leave(self, category: str, n: int = 1) -> None:
        """Count something left out by rule (a view, a memo, a lock, operational state)."""
        self.left_out[category] += n

    def doc(self) -> dict:
        kinds = sorted(set(self.old) | set(self.new))
        return {"schema": SCHEMA, **self.pair,
                "seconds": round(time.time() - self.started, 3),
                "counts": {k: {"old": self.old.get(k, 0), "new": self.new.get(k, 0)} for k in kinds},
                "files": dict(sorted(self.files.items())),
                "not_carried": sorted(self.not_carried, key=lambda r: (r["path"], r["reason"])),
                "left_out": dict(sorted(self.left_out.items())),
                "notes": self.notes}
