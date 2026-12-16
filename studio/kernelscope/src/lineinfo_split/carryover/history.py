"""Versions and history of an old store, as the item store holds them.

- A ``vindex.json`` version row becomes a ``version`` item of the kernel its original artifact
  names (``versions.artifact_of``), holding the frozen artifact and cubin that old release kept
  in ``D/versions/`` and, for a SASS-patch version, the slice of the
  kernel's patch history that re-adopts it (``patch.json``, as a build makes it). A row that
  retention thinned becomes a ``thinned`` item with its retention log row.
- A kernel whose working aliases (``<name>.json``, ``current:``, ``patch:``, ``rebuilt:``) name a
  version another kernel built gets its own instance of it (``versions.instance_id``), as a
  build of those bytes makes one: one kernel's removal never takes another's working state.
- ``xindex.json`` events become ``event`` items with their own sequence positions; the sequence
  head continues after the newest. ``actor_refs.json`` rows become each kernel's ``actors`` head,
  the store's ``positions`` table (undo, bookmarks) its ``positions`` head, and the store's
  made-up plan records the kernel's ``plans/made_up.json``.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Dict, Optional

from .. import items
from ..patch_stack import version_slice
from ..plan_eval import MADE_UP_FILE, MADE_UP_SCHEMA
from ..versions import alias_kernel, artifact_of, content_id, instance_id
from ..names import artifact_name
from .plan import Plan, seconds_ns, stamp_ns
from .source import (OldPair, SourceError, data_file, is_plain_dir, is_plain_file, read_bytes,
                     read_json)

# the alias forms a kernel's own builds move; any other names a version another kernel built
_WORKING = ("current:", "patch:", "rebuilt:")
_RETENTION_LOGS = ("retention/log.1.jsonl", "retention/log.jsonl")


def _working(alias: str) -> bool:
    return alias.startswith(_WORKING) or alias.endswith(".json")


def _retention_log(old: OldPair, plan: Plan) -> Dict[str, dict]:
    """{version id: its newest retention log row}, summary rows left out."""
    out: Dict[str, dict] = {}
    for rel in _RETENTION_LOGS:
        path = os.path.join(old.data, rel)
        try:
            data = read_bytes(path)
        except FileNotFoundError:
            continue
        for n, line in enumerate(data.splitlines(), 1):
            try:
                row = json.loads(line)
            except ValueError:
                plan.report.skip(f"data/{rel}:{n}", "a retention log line that is not JSON")
                continue
            if isinstance(row, dict) and not row.get("summary") and isinstance(row.get("id"), str):
                out[row["id"]] = row
    return out


def _patch_ids(old: OldPair, kernel: str) -> Dict[str, int]:
    """{version id: the id of the SASS patch that made it} from the kernel's patch history."""
    try:
        doc = read_json(os.path.join(old.work, kernel, "patches.json"))
    except SourceError:
        return {}
    patches = doc.get("patches") if isinstance(doc, dict) else None
    out = {}
    for pid, rec in (patches.items() if isinstance(patches, dict) else ()):
        if isinstance(rec, dict) and isinstance(rec.get("version_id"), str) and str(pid).isdigit():
            out[rec["version_id"]] = int(pid)
    return out


class _Versions:
    """The version rows of the old catalog, and the items and heads made of them."""

    def __init__(self, old: OldPair, plan: Plan):
        self.old, self.plan, self.report = old, plan, plan.report
        doc = old.catalog_doc("vindex.json")
        self.rows = doc.get("versions") if isinstance(doc.get("versions"), list) else []
        self.aliases = doc.get("aliases") if isinstance(doc.get("aliases"), dict) else {}
        rc = doc.get("ref_config")
        self.ref_config = rc if isinstance(rc, dict) else old.legacy_ptrs("ref_config")
        self.descs: Dict[str, dict] = {}
        self.patches: Dict[str, Dict[str, int]] = {}

    def collect(self) -> None:
        log = _retention_log(self.old, self.plan)
        for desc in self.rows:
            self.report.saw("version")
            vid = desc.get("id") if isinstance(desc, dict) else None
            where = f"data/vindex.json version {vid}"
            if not isinstance(vid, str) or content_id(vid) != vid:
                self.report.skip(where, "a version row without a v_<24 hex> id")
                continue
            kernel = artifact_of(desc)
            if kernel is None:
                self.report.skip(where, "the version names no artifact it was built as")
                continue
            if vid in self.descs:
                self.report.skip(where, "the version id is in the catalog twice; the first is carried")
                continue
            self.descs[vid] = desc
            if isinstance(desc.get("thinned"), dict):
                self._thinned(desc, kernel, log.get(vid), where)
            else:
                self._version(desc, kernel, vid, where)
        self._heads()

    def _thinned(self, desc: dict, kernel: str, row: Optional[dict], where: str) -> None:
        self.report.saw("thinned")
        vid, th = desc["id"], desc["thinned"]
        version = {k: v for k, v in copy.deepcopy(desc).items() if k != "thinned"}
        if row is None:
            # the log was rotated past it: the row says what the version itself still says
            row = {"t": th.get("t"), "run": "rt_carried", "by": "retention", "id": vid,
                   "target": kernel, "project": None, "label": desc.get("label"),
                   "created_at": desc.get("created_at"), "bytes": th.get("bytes"),
                   "reason": th.get("reason")}
        run = row.get("run") if isinstance(row.get("run"), str) else "rt_carried"
        self.plan.item("thinned", f"{vid}.{run}", {"log": dict(row, item=vid), "version": version},
                       kernel=kernel, where=where, created_ns=stamp_ns(desc.get("created_at")))

    def _version(self, desc: dict, kernel: str, iid: str, where: str, *,
                 as_kernel: Optional[str] = None) -> None:
        """Plan the version item ``iid`` of ``as_kernel`` (default: the kernel that built it)."""
        self.report.saw("version_item")
        own = as_kernel or kernel
        res = desc.get("resources") if isinstance(desc.get("resources"), dict) else {}
        meta = copy.deepcopy(desc)
        meta.pop("thinned", None)
        meta["resources"] = dict(res)
        if as_kernel is not None:
            meta["resources"]["original_artifact"] = f"{as_kernel}.json"
        files = {}
        art = data_file(self.old, res.get("artifact"), "versions")
        if art is not None:
            files["artifact.json"] = self.plan.file(art)
            meta["resources"]["artifact"] = items.ref("version", iid, "artifact.json")
        else:
            self.report.skip(f"data/{res.get('artifact')}", f"version {desc['id']}'s frozen "
                             "artifact is missing; the version is carried without it")
        if res.get("cubin"):
            cubin = data_file(self.old, res.get("cubin"), "versions")
            if cubin is not None:
                files["kernel.cubin"] = self.plan.file(cubin)
                meta["resources"]["cubin"] = items.ref("version", iid, "kernel.cubin")
            else:
                self.report.skip(f"data/{res.get('cubin')}", f"version {desc['id']}'s frozen "
                                 "cubin is missing; the version is carried without it")
        patch = self._patch(desc, kernel)
        if patch is not None:
            files["patch.json"] = patch
            meta["resources"]["patch"] = items.ref("version", iid, "patch.json")
        self.plan.item("version", iid, meta, kernel=own, where=where,
                       created_ns=stamp_ns(desc.get("created_at")), files=files)

    def _patch(self, desc: dict, kernel: str) -> Optional[bytes]:
        """``patch.json`` for a SASS-patch version (versions._publish_version's bytes), or None."""
        if (desc.get("lineage") or {}).get("kind") != "sass-patch":
            return None
        if kernel not in self.patches:
            self.patches[kernel] = _patch_ids(self.old, kernel)
        pid = self.patches[kernel].get(desc["id"])
        got = version_slice(self.old.work, kernel, pid) if pid is not None else None
        if got is None:
            self.report.skip(f"work/{kernel}/patches.json", f"SASS-patch version {desc['id']}'s "
                             "patch record is no longer in its kernel's patch history, so the "
                             "version carries no patch slice")
            return None
        tree, pid = got
        tree["patches"][str(pid)]["version_id"] = desc["id"]
        return json.dumps(tree, indent=1, sort_keys=True).encode("utf-8")

    def _heads(self) -> None:
        """Each alias into its kernel's plan, and an own instance for every working alias that
        names a version another kernel built."""
        instances = set()
        for alias, vid in self.aliases.items():
            self.report.saw("alias")
            kernel = alias_kernel(alias)
            where = f"data/vindex.json alias {alias}"
            if kernel is None or not isinstance(vid, str):
                self.report.skip(where, "an alias of no known form, or naming no version")
                continue
            desc = self.descs.get(content_id(vid) or "")
            if desc is None:
                self.report.skip(where, f"it names version {vid}, which the catalog does not hold")
                continue
            if isinstance(desc.get("thinned"), dict):
                self.report.skip(where, f"it names version {vid}, which retention thinned")
                continue
            owner = artifact_of(desc)
            if _working(alias) and owner != kernel and (vid, kernel) not in instances:
                instances.add((vid, kernel))
                self._version(desc, owner, instance_id(vid, kernel), where, as_kernel=kernel)
            st = self.plan.kernel(kernel)
            if st is not None:
                # another kernel's build is named by its exact instance, as a build of that
                # kernel stores it (versions.snapshot_version); a working alias by the kernel's own
                st.aliases[alias] = (vid if owner == kernel or _working(alias)
                                     else instance_id(content_id(vid), owner))
        for name, cfg in self.ref_config.items():
            if isinstance(cfg, dict):
                self.report.saw("ref_config")
                st = self.plan.kernel(name)
                if st is not None:
                    st.ref_config[name] = cfg


def _events(old: OldPair, plan: Plan) -> None:
    rows = plan.report.objects(old.catalog("xindex.json", "events"), "event",
                               "data/xindex.json events")
    rows.sort(key=lambda e: e.get("seq") if isinstance(e.get("seq"), int) else 0)
    top = 0
    for ev in rows:
        plan.report.saw("event")
        where = f"data/xindex.json event {ev.get('id')}"
        if not isinstance(ev.get("seq"), int):
            plan.report.skip(where, "an event without a sequence position")
            continue
        if plan.item("event", ev.get("id"), ev, kernel=ev.get("name"), where=where,
                     created_ns=seconds_ns(ev.get("t")) or stamp_ns(ev.get("created_at"))):
            top = max(top, ev["seq"])
    if top:
        plan.seq_next = top + 1


def _actors(old: OldPair, plan: Plan) -> None:
    """``actor_refs.json`` rows -> each kernel's ``actors`` head (items/actor_refs.py)."""
    doc = read_json(os.path.join(old.data, "actor_refs.json")) or {}
    versions = {r["id"]: r["meta"].get("version_id") for r in plan.items["event"]}
    for row in doc.get("refs") or [] if isinstance(doc, dict) else []:
        plan.report.saw("actor_head")
        if not (isinstance(row, dict) and isinstance(row.get("actor"), str)
                and isinstance(row.get("event_id"), str) and row.get("kind", "head") == "head"):
            plan.report.skip("data/actor_refs.json", f"an actor row that is not a head: {row!r:.80}")
            continue
        st = plan.kernel(row.get("name"))
        if st is None:
            continue
        st.actors = st.actors or {"heads": {}}
        t = row.get("t")
        st.actors["heads"][row["actor"]] = {
            "event_id": row["event_id"], "version_id": versions.get(row["event_id"]),
            "t": t if isinstance(t, int) and not isinstance(t, bool) else 0,
            "checkout": bool(row.get("checkout"))}


def _positions(old: OldPair, plan: Plan) -> None:
    """The store's ``positions`` rows -> each target's ``positions`` head ({kind: {actor: doc}})."""
    for r in old.rows("positions", "actor, target, kind, doc"):
        plan.report.saw("position")
        where = f"data/store/graph.sqlite positions {r['actor']}/{r['target']}/{r['kind']}"
        try:
            doc = json.loads(r["doc"])
        except (TypeError, ValueError):
            plan.report.skip(where, "a position whose document is not JSON")
            continue
        st = plan.kernel(r["target"])
        if st is None:
            continue
        st.positions = st.positions or {}
        st.positions.setdefault(r["kind"], {})[r["actor"]] = doc


def _made_up(old: OldPair, plan: Plan) -> None:
    """The store's made-up plan records -> the kernel's ``plans/made_up.json``
    (serve/plan_names.py:record_made_up)."""
    if "plans" not in old.tables():
        return
    kernels = {r["id"]: r for r in old.rows("kernels", "id, project_id, target_id")}
    by_kernel: Dict[str, dict] = {}
    for r in old.rows("plans", "kernel_id, kind, name, blob"):
        if r["kind"] != "made_up":
            continue
        plan.report.saw("made_up_plan")
        k = kernels.get(r["kernel_id"])
        where = f"data/store/graph.sqlite plans made_up {r['name']}"
        if k is None:
            plan.report.skip(where, "its kernel row is not in the store")
            continue
        name = (k["target_id"] if k["project_id"] == "scratch"
                else artifact_name(k["project_id"], k["target_id"]))
        if not all(is_plain_dir(path) for path in (os.path.join(old.work, name),
                                                  os.path.join(old.work, name, 'plans'))):
            plan.report.skip(where, 'its plan directory is not plain; no generated index is written through a link')
            continue
        blob = old.blob_path(r["blob"])
        try:
            rec = json.loads(read_bytes(blob)) if blob else None
        except (OSError, ValueError, SourceError):
            rec = None
        if not isinstance(rec, dict):
            plan.report.skip(where, "its record's blob is missing or not JSON")
            continue
        if not is_plain_file(os.path.join(old.work, name, "plans", r["name"])):
            plan.report.skip(where, f"its plan file is not in work/{name}/plans")
            continue
        by_kernel.setdefault(name, {})[r["name"]] = {
            "plan_sha256": rec.get("plan_sha256"),
            "placeholders": [str(p) for p in rec.get("placeholders") or []]}
    for name, plans in sorted(by_kernel.items()):
        st = plan.kernel(name)
        if st is not None:
            body = json.dumps({"schema": MADE_UP_SCHEMA, "plans": plans}, indent=1, sort_keys=True)
            st.generated.append(("work", f"{name}/plans/{MADE_UP_FILE}", body.encode() + b"\n"))


def collect(old: OldPair, plan: Plan) -> Dict[str, dict]:
    """Plan the old store's versions and history -> {version id: descriptor}, for the captures
    that name a version."""
    v = _Versions(old, plan)
    v.collect()
    _events(old, plan)
    _actors(old, plan)
    _positions(old, plan)
    _made_up(old, plan)
    return v.descs
