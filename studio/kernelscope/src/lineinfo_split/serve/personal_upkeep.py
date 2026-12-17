"""The upkeep of a person's workspace.

the maintainer, 2026-12-03: "Retention for registered users: only sources and builds survive past 24 h." So in a
person's workspace, what a new run or build makes again goes once it was last written ``results_hours`` ago.
It is a ``retention.personal`` setting (lineinfo_split/retention.py), and 0 turns it off. The owner's shared
workspace never runs it. A cap on a person's builds (about 100 MiB) is not part of it yet: it comes as a row of
its own.

It reuses what already deletes, so it keeps what that keeps: the old-data free (serve/space.py:free_old).
Runs, run notes, captures, comparisons, failed runs, run files, caches and build leftovers go, while versions,
sources, plan files and their inputs, imported kernels' files, and every result a verdict, a review, a bookmark
or a plan names stay.

Only the person's own serve runs it, inside its own confinement, and only when its front asks over the control
channel with its policy now, while the serve is not serving its person: just before an idle stop, and after a
quiet start of a stopped serve whose oldest result has come of age (serve/people_backends.py:_stop_idle,
_quiet_upkeep). The serve runs one pass at a time, all of it under the exclusive side of its op lock, so no
request of the person's saves a plan or a bookmark between the pass's reading of them and its removals
(serve/server.py:upkeep_for_front, _gated_upkeep), and no exit of the serve cuts a pass partway
(personal_backend.py:stopper). What it cannot judge it keeps and counts in its answer's ``kept_unsure``: an
item with no time or whose document or owner cannot be read, and every candidate when a plan cannot be read
whole. An old file it could not delete counts there too, and brings the next pass within the hour. It is best
effort: what a request is using stays for the next pass, and it never marks the workspace full, which stays the
size rule's word.
"""
from __future__ import annotations

import time
from typing import Optional

HOUR_NS = 3600 * 10 ** 9
# how soon the upkeep comes back for old data it passed over because a request was using it or a batch was kept whole
# (changed or slow), or that it could not delete
IN_USE_AGAIN_S = 3600
# the retention.personal settings the upkeep runs by; the front asks by these alone, and compares them alone
KEYS = ("results_hours",)


def policy_of(settings: dict) -> dict:
    """The upkeep's policy in ``settings`` (``retention.personal``): its :data:`KEYS`, 0 for one missing."""
    return {key: settings.get(key) or 0 for key in KEYS}


def on(policy: dict) -> bool:
    """Whether ``policy`` (``retention.personal``) turns the upkeep on. A policy from a front older than this
    setting does not name it, so it turns nothing on."""
    return bool(policy.get("results_hours"))


def run(data_dir: str, workdir: str, policy: dict, now_ns: Optional[int] = None) -> dict:
    """One upkeep of the workspace -> ``{results, next_due, kept_unsure}``: what it freed (serve/space.py:
    free_old's answer), None when it is off, ``next_due``, the unix time in seconds at which the oldest result
    left turns ``results_hours`` old, an hour on at the latest when a request kept old data in use, a batch was
    kept whole as changed or slow, or an old file could not be deleted, or None when none is left or the upkeep is
    off, and ``kept_unsure``, how many items it kept because it could not judge them (no time, an unreadable
    document or owner, or a plan it could not read whole) or could not delete them."""
    from . import space
    now = time.time_ns() if now_ns is None else int(now_ns)
    hours = policy.get("results_hours") or 0
    out = {"results": None, "next_due": None}
    doubt: set = set()
    if hours:
        before = now - int(hours * HOUR_NS)
        out["results"] = space.free_old(data_dir, workdir, hours / 24, now_ns=now, doubt=doubt)
        young = space.oldest_young_ns(data_dir, workdir, before)
        due = None if young is None else young / 1e9 + hours * 3600
        kept = out["results"]["kept"]
        # a batch kept whole because a text changed during it or its store write could not be had in time
        # (space.CHANGED, space.SLOW) is judged again at the next pass, as main's failed write was asked again
        whole = tuple(f".{reason}.n" for reason in (space.CHANGED, space.SLOW))
        skipped = any(n for key, n in kept.items() if key.endswith(whole))
        if kept["in_use_bytes"] or skipped or any(kind == space.UNDELETED for kind, _what in doubt):
            due = min(due if due is not None else float("inf"), now / 1e9 + IN_USE_AGAIN_S)
        out["next_due"] = due
    out["kept_unsure"] = len(doubt)
    return out
