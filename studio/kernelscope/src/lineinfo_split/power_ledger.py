"""Reading the serve's ledger of KernelBox power artifacts (``<data_dir>/power_artifacts.jsonl``).

serve/power_store.py writes the ledger and works through it: one line per raw power series that
KernelBox stored as an artifact, then the run that claims it, its copy and its delete. This module is
the ledger's reading half, :func:`fold` and :func:`run_series`, kept outside the serve so that code
which runs without the web server (the tutorial's starter pack, tutorial_bundle.py) can ask where a
run's series stands without importing the serve (tests/test_serve_import_ratchet.py). The writes,
their lock, the compaction and the drain stay in serve/power_store.py, which reads the ledger here.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

from .saved_endpoint import endpoint_id

LEDGER_NAME = "power_artifacts.jsonl"
#: failed copies before the worker deletes the artifact without one
COPY_ATTEMPTS = 3


def ledger_path(data_dir: str) -> str:
    return os.path.join(data_dir, LEDGER_NAME)


def events(data_dir: str) -> list:
    """The ledger's lines as dicts, in order, each with a string ``ev``."""
    try:
        with open(ledger_path(data_dir), "rb") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        try:
            ev = json.loads(ln)
        except ValueError:
            continue                            # a torn last line: the next append heals it
        if isinstance(ev, dict) and isinstance(ev.get("ev"), str):
            out.append(ev)
    return out


def fold(data_dir: str) -> Dict[str, dict]:
    """The ledger's open entries by artifact id: ``{boundary, endpoint_id, t, claim, copied,
    deleted, copy_failures, unreachable, unreachable_since, why, copy_why}``, where ``claim`` is
    the run's (``run_id`` None: delete only). A run reaped before its copy (``reaped``) leaves a
    delete only."""
    out: Dict[str, dict] = {}
    reaped = set()
    for ev in events(data_dir):
        if ev["ev"] == "reaped":
            reaped.update(r for r in ev.get("run_ids") or () if isinstance(r, str))
            continue
        aid = ev.get("id")
        if not isinstance(aid, str):
            continue
        e = out.setdefault(aid, {"boundary": None, "endpoint_id": None, "t": ev.get("t"),
                                 "claim": None, "copied": False, "deleted": False,
                                 "copy_failures": 0, "unreachable": 0, "why": None,
                                 "unreachable_since": None, "copy_why": None})
        # a line written before the ledger kept digests holds the URL itself (saved_endpoint.py)
        got = {"boundary": ev.get("boundary"),
               "endpoint_id": ev.get("endpoint_id") or endpoint_id(ev.get("endpoint"))}
        for k, v in got.items():
            if v is not None and e[k] is None:
                e[k] = v
        if ev["ev"] == "claim":
            e["claim"] = {k: ev.get(k) for k in ("run_id", "name", "dir", "map", "withheld")}
        elif ev["ev"] == "copied":
            e["copied"] = True
        elif ev["ev"] == "deleted":
            e["deleted"] = True
        elif ev["ev"] == "abandoned":
            e["deleted"], e["abandoned"], e["why"] = True, True, ev.get("why")
        elif ev["ev"] == "failed":
            e["why"] = ev.get("why")
            if ev.get("unreachable"):
                e["unreachable"] += 1
                since = ev.get("since") or ev.get("t")
                if isinstance(since, (int, float)):
                    e["unreachable_since"] = min(e["unreachable_since"] or since, since)
                continue
            # any other failure ends a stretch of unreachable ones: an ordinary one reached the
            # boundary, and an unreadable registry or an unresolved endpoint says nothing about it,
            # so giving up needs DELETE_ATTEMPTS of them in a row.
            # The price: a permanent refusal between hourly timeouts is retried each drain.
            e["unreachable"], e["unreachable_since"] = 0, None
            if ev.get("step") == "copy":
                e["copy_failures"] += 1
                e["copy_why"] = ev.get("why")
    for e in out.values():
        c = e["claim"]
        if c and c.get("run_id") in reaped and not e["copied"]:
            e["claim"] = dict(c, run_id=None, reaped=True)
    return out


def needs_copy(e: dict) -> bool:
    """Whether the drain still copies a :func:`fold` entry's series into its run."""
    c = e.get("claim") or {}
    return (bool(c.get("run_id")) and bool(c.get("dir")) and not e["copied"]
            and not e["deleted"] and e["copy_failures"] < COPY_ATTEMPTS)


def run_series(data_dir: str, run_id: str) -> Optional[dict]:
    """Where ``run_id``'s copied series stands in the ledger: ``{state, boundary, why}`` with
    state "pending" (to copy), "failed" (given up; deleted or to delete uncopied) or "copied";
    None when no artifact names the run."""
    got = None
    for aid, e in fold(data_dir).items():
        c = e.get("claim") or {}
        if c.get("run_id") != run_id:
            continue
        st = ("copied" if e["copied"] else
              "pending" if needs_copy(e) else "failed")    # abandoned: failed
        got = {"state": st, "boundary": e["boundary"], "artifact_id": aid,
               **({"why": e["why"]} if e.get("why") else {})}
    return got
