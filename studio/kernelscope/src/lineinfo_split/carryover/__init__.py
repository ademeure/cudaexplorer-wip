"""The cut-over carry-over: an old store's data and work pair into a fresh item store.

:func:`carry_over` reads an old pair without writing to it and publishes what a person would miss
into an empty destination pair through the item store's own writers: every kernel's own files,
versions and history, runs with their payloads, captures, projects and the workspace's shared
records. Views, memos, caches, the old store's operational tables and locks are left out, because
the item store derives them or has no use for them. Payload files are copied too, so retiring the archived source cannot truncate a new item.

Modules:

- ``source``: reading the old pair as the old release reads it (catalogs, the store's tables, blobs).
- ``plan``: the whole plan of what will be written, gathered before the first write.
- ``history``: versions, aliases, thinned versions, events, actor heads, positions, made-up plans.
- ``runs``: runs and their payloads, failed runs, and the capture catalogs.
- ``authored``: kernels' own files, picker and meta rows, projects, shared records, the inventory.
- ``publish``: claiming the destination, writing the plan, the finished record.
- ``verify``: counting what the destination holds, for the report.
- ``report``: the report: counts per kind, old and new, and everything not carried.
- ``legacy_cache_retire``: the operator's separate, offline retirement of old source caches at GO.
"""
from __future__ import annotations

import os
import shutil

from .. import items
from . import authored, history, links, publish, runs, verify
from .plan import Plan
from .report import Report
from .source import OldPair, SourceError


class CarryError(RuntimeError):
    """An incomplete private carry. Its source is unchanged; the controller owns retry."""
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def carry_over(old_data: str, old_work: str, new_data: str, new_work: str, *,
               in_place: bool = False) -> dict:
    """Build a fresh private pair. In-place staging is later activated at the source's paths.

    Ordinary relocation publishes paths into the given destination. A self-host cutover
    keeps its stopped source in place until this private copy and its final barrier finish.
    """
    old_data, old_work = os.path.realpath(old_data), os.path.realpath(old_work)
    new_data, new_work = os.path.realpath(new_data), os.path.realpath(new_work)
    if os.path.commonpath((new_data, new_work)) in (new_data, new_work):
        raise CarryError("overlapping_pairs", "the destination data and work directories overlap")
    for source in (old_data, old_work):
        for target in (new_data, new_work):
            if os.path.commonpath((source, target)) in (source, target):
                raise CarryError("overlapping_pairs", "the source and private destination overlap")
    scratch = os.path.join(new_data, ".carry-source")
    old = OldPair(old_data, old_work, scratch)
    claimed = False
    try:
        old.check()
        with publish.lease(new_data, new_work):
            publish.claim(new_data, new_work)
            claimed = True
            report = Report(old_data, old_work, new_data, new_work)
            report.notes.append("payload files are independent copies of the archived source")
            plan = Plan(report, in_place=in_place)
            if in_place:
                report.pair['published'] = dict(plan.published)
            descs = history.collect(old, plan)
            runs.collect(old, plan, descs)
            authored.collect(old, plan)
            links.prepare(plan)
            authored.inventory(old, plan)
            old.close()
            if os.path.exists(scratch):
                shutil.rmtree(scratch)
            publish.Writer(new_data, new_work, plan).run()
            verify.count(new_data, new_work, plan, report)
            return report.doc()
    except (SourceError, items.ItemError, publish.DestinationError, OSError) as exc:
        raise CarryError(getattr(exc, 'code', 'carryover_io'), str(exc)) from exc
    finally:
        old.close()
        if claimed and os.path.exists(scratch):
            shutil.rmtree(scratch)
