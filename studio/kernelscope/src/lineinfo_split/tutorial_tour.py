"""Read the sources-only tutorial registry (``tour.json``, schema tutorial-registry@1).

Each row holds only a tutorial's name, title and reading order.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

SCHEMA = "tutorial-registry@1"
FILE = "tour.json"


class TourError(ValueError):
    """tour.json is not a tutorial-registry@1 document this code can read."""


def default_path() -> Path:
    from .tutorial import default_tutorial_dir
    return default_tutorial_dir() / FILE


def load_tour(path=None) -> dict:
    p = Path(path) if path else default_path()
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise TourError(f"{p}: unreadable: {e}") from e
    bad = check(doc)
    if bad:
        raise TourError(f"{p}: " + "; ".join(bad[:5]))
    return doc


def check(doc) -> List[str]:
    """What is wrong with ``doc`` as a tutorial registry ([] = fine)."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"schema is not {SCHEMA}"]
    if set(doc) != {"schema", "tutorials"} or not isinstance(doc["tutorials"], list):
        return ["a registry needs schema and tutorials"]
    names, orders, errors = set(), set(), []
    for row in doc["tutorials"]:
        if (not isinstance(row, dict) or set(row) != {"name", "title", "order"}
                or not isinstance(row.get("name"), str)
                or not re.fullmatch(r"[a-z][a-z0-9_]*", row["name"])
                or not isinstance(row.get("title"), str) or not row["title"].strip()
                or type(row.get("order")) is not int or row["order"] < 1):
            errors.append("a registry row needs a name, title and positive integer order")
            continue
        if row["name"] in names or row["order"] in orders:
            errors.append("registry names and orders must be unique")
        names.add(row["name"])
        orders.add(row["order"])
    if orders != set(range(1, len(doc["tutorials"]) + 1)):
        errors.append("registry orders must be consecutive from 1")
    return errors
