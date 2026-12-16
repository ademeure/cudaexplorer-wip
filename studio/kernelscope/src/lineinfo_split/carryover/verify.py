"""Counting what a carried store holds, read back through the item store's own readers, under the
same names the old store's records were counted under (report.Report.saw)."""
from __future__ import annotations

import json
import os

from .. import catalog_heads, items, versions
from lineinfo_split.items import actor_refs
from ..plan_eval import MADE_UP_FILE
from lineinfo_split.items.run_payloads import FILE_ROLES, H5_EXPORT
from .plan import Plan
from .report import Report


def count(data_dir: str, workdir: str, plan: Plan, report: Report) -> None:
    new = report.new
    every = {kind: items.list_items(data_dir, kind) for kind in sorted(items.KINDS)}
    # The working snapshots (publish.Writer.working) count only under working_snapshot, so a
    # version or an alias that the carry lost still reads as lost in its own kind.
    carried = [d for d in every["version"]
               if (d["meta"].get("origin") or {}).get("kind") != "carry-over"]
    new["version_item"] = len(carried)
    new["version"] = len({versions.content_id(d["id"]) for d in carried}
                         | {d["meta"]["log"].get("id") for d in every["thinned"]})
    new["thinned"] = len(every["thinned"])
    new["event"] = len(every["event"])
    new["run"] = len(every["run"])
    new["payload"] = sum(1 for d in every["payload"] if d["meta"].get("role") in FILE_ROLES)
    new["h5_export"] = sum(1 for d in every["payload"] if d["meta"].get("role") == H5_EXPORT)
    new["failed"] = len(every["failed"])
    for d in every["capture"] + every["compare"]:
        owner = d.get("owner") or {}
        if owner.get("kind") == "run":
            new["capture"] += 1
        else:
            new[f"{d['kind']}:{(d.get('meta') or {}).get('type')}"] += 1
    old_aliases = {a for st in plan.kernels.values() for a in st.aliases}
    new["alias"] = len(old_aliases & versions.alias_map(data_dir).keys())
    names = items.heads.kernels(data_dir)
    for k in names:
        rc = items.heads.read(data_dir, k, "aliases").get("ref_config") or {}
        new["ref_config"] += len(rc)
        pos = items.heads.read(data_dir, k, "positions")
        new["position"] += sum(len(v) for v in pos.values() if isinstance(v, dict))
    new["actor_head"] = len(actor_refs.rows(data_dir))
    new["kernel"] = sum(1 for k in plan.kernels if items.heads.alive(data_dir, k))
    new["picker_row"] = len(catalog_heads.picker_rows(data_dir))
    new["meta_row"] = len(catalog_heads.meta_rows(data_dir))
    for k in plan.kernels:
        path = os.path.join(workdir, k, "plans", MADE_UP_FILE)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                new["made_up_plan"] += len(json.load(f).get("plans") or {})
    pdir = os.path.join(data_dir, "projects")
    if os.path.isdir(pdir):
        from ..items.pack import project_id
        new["project"] = len({project_id(n) for n in os.listdir(pdir)
                              if not n.endswith(".lock")})
    new["workspace_file"] = sum(1 for _root, rel, _src in plan.workspace
                                if not rel.startswith("projects/"))
