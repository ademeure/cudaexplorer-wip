#!/usr/bin/env python3
"""Make a small test state from a real KernelScope state: only what the
tutorial offer and its upgrade read (docs/TUTORIAL_BUNDLES.md, "Upgrading a
tutorial an offer installed"). The source is read only, never written.

  tutorial_state_fixture.py --data D --work W --out DIR

DIR gets data/, work/ and fixture_manifest.json (each copied file's sha256 and origin). The
source is an item store (lineinfo_split.items): DIR gets its layout stamp, the offered
record, the tutorials' artifacts and reference twins, their heads, every item of theirs whole
(with the items those own) and their work dirs. A view is rendered again in DIR from what was
copied; a catalog no renderer builds yet is copied with only the tutorials' rows and the files
they name. A fixture holds host paths and kernel names, so it stays machine-local; see
tests/test_tutorial_upgrade.py (KSCOPE_LIVE_STATE_DATA / KSCOPE_LIVE_STATE_WORK)."""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from lineinfo_split import items, tutorial, tutorial_bundle  # noqa: E402
from lineinfo_split.items import heads, views  # noqa: E402

SCHEMA = "tutorial-state-fixture@2"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(p: Path):
    with open(p, "rb") as f:
        return json.loads(f.read())


def _rendered(name: str) -> bool:
    return views.VIEWS[name][1] is not None


def _their_items(data: Path, arts) -> list:
    """``(kind, id)`` of every live item of the kernels ``arts``, with every item those own."""
    got = {(kind, d["id"]) for kind in sorted(items.KINDS) for n in sorted(arts)
           for d in items.list_items(str(data), kind, kernel=n)}
    todo = list(got)
    while todo:
        owner = todo.pop()
        for kind in sorted(items.KINDS):
            for d in items.list_items(str(data), kind, owner=owner):
                if (kind, d["id"]) not in got:
                    got.add((kind, d["id"]))
                    todo.append((kind, d["id"]))
    return sorted(got)


def make(data: Path, work: Path, out: Path, names=None) -> dict:
    data, work, out = data.resolve(), work.resolve(), out.resolve()
    if out.exists():
        raise SystemExit(f"tutorial_state_fixture: {out} exists")
    if out == data or data in out.parents or out == work or work in out.parents:
        raise SystemExit("tutorial_state_fixture: --out may not be inside the source state")
    try:
        layout = _load(data / items.FORMAT_FILE).get("layout")
    except (OSError, ValueError, AttributeError):
        layout = None
    if layout != items.LAYOUT:
        raise SystemExit(f"tutorial_state_fixture: {data} is not an item store ({items.LAYOUT}); "
                         "start a serve of this release on it first")
    names = sorted(names or (d.name for d in tutorial.tutorial_kernels()))
    arts = {n for t in names for n in (t, t + "__ref")}
    copied = {}

    def put(src: Path, rel: str):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied[rel] = _sha(dst)

    def put_json(rel: str, doc):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(doc, indent=1))
        copied[rel] = _sha(dst)

    for f in (tutorial_bundle.OFFERED_FILE,):
        if (data / f).is_file():
            put(data / f, f"data/{f}")
    for n in sorted(arts):
        for f in (f"{n}.json", f"{n}.fast.json"):
            if (data / f).is_file():
                put(data / f, f"data/{f}")
    # every item of theirs whole: its directory as published, item.json included
    their = _their_items(data, arts)
    for kind, iid in their:
        src = Path(items.item_dir(str(data), kind, iid))
        for p in sorted(src.rglob("*")):
            if p.is_file() and not p.is_symlink():
                put(p, f"data/{p.relative_to(data)}")

    metadata = items.export_metadata(str(data))
    wanted = set(their)
    selected = {**metadata,
                "kernels": [n for n in metadata["kernels"] if n in arts],
                "items": [row for row in metadata["items"]
                          if (row["document"]["kind"], row["document"]["id"]) in wanted],
                "heads": [row for row in metadata["heads"] if row["kernel"] in arts]}
    items.import_metadata(str(out / "data"), selected, initialize=True)
    copied["data/" + items.FORMAT_FILE] = _sha(out / "data" / items.FORMAT_FILE)
    record = views.document(str(data), "tutorials_offered")
    if record is not None:
        if not (isinstance(record, dict) and record.get("schema") == tutorial_bundle.OFFERED_SCHEMA
                and isinstance(record.get("names"), list)):
            raise tutorial_bundle.TutorialError("bad_record", "The offered tutorial record is invalid.")
        tutorial_bundle.write_offered(str(out / "data"), record)
    # a catalog no renderer builds yet still holds its rows: copy only the tutorials' ones
    files, vids, counts = set(), set(), {"items": len(their)}

    def ours(row):
        return isinstance(row, dict) and (row.get("artifact") in arts or row.get("name") in arts
                                          or (row.get("seeded") or {}).get("kernel") in names)

    def catalog(name: str) -> dict:
        p = Path(views.path(str(data), name))
        return _load(p) if p.is_file() else {}

    def name_files(rows):
        for r in rows:
            files.update(r[k] for k in ("file", "ktime_file", "sasstrace_file", "records_file")
                         if isinstance(r.get(k), str))
            if isinstance(r.get("version_id"), str):
                vids.add(r["version_id"])
            if r.get("kind") == "profile" and isinstance(r.get("id"), str):
                files.update(str(p.relative_to(data))
                             for p in (data / "ncu_reports").glob(f"*-{r['id']}.source.json"))
    # the run rows, rendered from the run items (they came with their items) or, before rindex had a
    # renderer, from its file: the versions and files they name are collected either way
    if _rendered("rindex"):
        body = views.render(str(data), "rindex")
        rindex = json.loads(body) if body else {}
    else:
        rindex = catalog("rindex")
    runs = [r for r in rindex.get("runs") or [] if ours(r)]
    name_files(runs)
    counts["runs"] = len(runs)
    if not _rendered("rindex"):
        put_json("data/rindex.json", {**{k: v for k, v in rindex.items() if k != "runs"}, "runs": runs})
    if not _rendered("tindex"):
        tindex = catalog("tindex")
        tk = [r for r in tindex.get("kernels") or [] if ours(r)]
        td = [r for r in tindex.get("tdiffs") or [] if ours(r)
              or any(r.get(k) in {t.get("id") for t in tk} for k in ("a_trace_id", "b_trace_id"))]
        name_files(tk + td)
        put_json("data/tindex.json", {**{k: v for k, v in tindex.items() if k not in ("kernels", "tdiffs")},
                                      "kernels": tk, "tdiffs": td})
        counts.update(traces=len(tk), tdiffs=len(td))
    if not _rendered("vindex"):
        # the tutorials' aliases and every version they or their rows name, with its files
        vindex = catalog("vindex")
        aliases = {a: v for a, v in (vindex.get("aliases") or {}).items()
                   if any(a in (f"{n}.json", f"current:{n}", f"ref:{n}") or a.startswith(f"patch:{n}:")
                          or a.startswith(f"variant:{n}:") for n in arts)}
        vids |= set(aliases.values())
        for n in arts:
            pj = work / n / "patches.json"
            if pj.is_file():
                vids |= {r.get("version_id") for r in (_load(pj).get("patches") or {}).values()
                         if isinstance(r, dict) and r.get("version_id")}
        versions = [v for v in vindex.get("versions") or [] if isinstance(v, dict) and v.get("id") in vids]
        for v in versions:
            files.update(rel for rel in ((v.get("resources") or {}).get(k) for k in ("artifact", "cubin"))
                         if isinstance(rel, str))
        put_json("data/vindex.json", {**{k: x for k, x in vindex.items() if k not in ("versions", "aliases")},
                                      "versions": versions, "aliases": aliases})
        counts["versions"] = len(versions)
    for rel in sorted(files):
        # a file inside an item came with its item, and one of a gone item is left out
        if rel.startswith("items/"):
            continue
        if (data / rel).is_file() and not (data / rel).is_symlink():
            put(data / rel, f"data/{rel}")
    for n in sorted(arts):
        if (work / n).is_dir():
            for p in sorted((work / n).rglob("*")):
                if p.is_file() and not p.is_symlink() and not p.name.endswith((".lock", ".buildlock")):
                    put(p, f"work/{p.relative_to(work)}")
    items.flush(str(out / "data"))
    copied["data/store.sqlite"] = _sha(out / "data" / "store.sqlite")
    man = {"schema": SCHEMA, "source": {"data": str(data), "work": str(work)},
           "made_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "tutorials": names, "rows": counts, "files": dict(sorted(copied.items()))}
    (out / "fixture_manifest.json").write_text(json.dumps(man, indent=1))
    return man


def check(out: Path) -> list:
    """The files that differ from the fixture's manifest (none: intact)."""
    man = _load(out / "fixture_manifest.json")
    return sorted(rel for rel, sha in man["files"].items()
                  if not (out / rel).is_file() or _sha(out / rel) != sha)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="the state's data dir (read only)")
    ap.add_argument("--work", required=True, help="the state's work dir (read only)")
    ap.add_argument("--out", required=True, help="a new directory")
    ap.add_argument("--kernel", action="append", help="only these tutorials (default: every shipped one)")
    a = ap.parse_args(argv)
    man = make(Path(a.data), Path(a.work), Path(a.out), a.kernel)
    print(json.dumps({"out": a.out, "files": len(man["files"]), "rows": man["rows"],
                      "bytes": sum(os.path.getsize(Path(a.out) / r) for r in man["files"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
