"""The tutorial@1 bundle's parts that never build or seed: reading a recording, the
shipped archive and its redaction, build.json policy, and the offered/upgrade state of a
data dir. tutorial.py drives them."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import io
import json
import lzma
import os
import re
import stat
import subprocess
import tarfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from rsi_core import io as _rio
from rsi_core import toolkit as _toolkit
from rsi_core.arches import ALL_ARCHS, canonical_arch

from . import saved_endpoint
from .names import is_twin, kernel_of, twin_name
from .items.workspace_records import (  # noqa: F401  (tutorial.py and the tests read them here)
    TUTORIAL_FILE as OFFERED_FILE, TUTORIAL_SCHEMA as OFFERED_SCHEMA, TutorialError, read_offered,
    write_offered)

SCHEMA = "tutorial@1"
MANIFEST = "manifest.json"
ARCHIVE = "captures.tar.xz"
KINDS = ("timing", "run", "ktime", "sasstrace", "trace", "btrace", "profile")
#: a bundle path component may not be one of these (the release packager drops them)
_FORBIDDEN_PARTS = frozenset({"build", "target", "node_modules", "__pycache__"})
_TAR_MTIME = 0
_HOST_LOCAL_KEYS = ("actor",)
TUTORIAL_DIR = Path(__file__).resolve().parents[2] / "demos" / "tutorial"
_NO_REPORT = "the .ncu-rep is not shipped with the tutorial bundle"
#: a run of more than 64 characters of base64's alphabets, standard or URL-safe: the door's preview snapshot refuses a
#: reply that holds one (studio/cloud/preview_build.py, _LONG_BASE64), and a few of NCU's metric names are such runs
#: ("lts__average_t_sectors_requested_srcunit_tex_op_read_vs_returned_sectors_realtime")
_LONG_RUN = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{65}")
SEED_ACTOR = "system:tutorial"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(obj) -> bytes:
    """A row as a bundle member: sorted keys, one line per field, UTF-8."""
    return (json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False)
            + "\n").encode("utf-8")


def read_json(path: str):
    with open(path, "rb") as f:
        return json.loads(f.read())


def view_path(data_dir: str, name: str) -> str:
    """The path of view ``name`` (``rindex``, ``tindex``, ...) in the data dir: a catalog the
    item store renders, which a reader reads as it is and never writes."""
    from .items import views
    return views.path(data_dir, name)


def data_path(data_dir: str, rel) -> Optional[str]:
    """The file a row names by its data-dir path, or None when it cannot be there. A path inside
    an item (``items/<kind>/<id>/<file>``) opens in the item's live publication, so a removed,
    expired or replaced item reads as missing; any other name is a file of the data dir."""
    if not isinstance(rel, str) or not rel:
        return None
    if rel == "items" or rel.startswith("items/"):
        from . import items
        try:
            return items.resolve(data_dir, rel)
        except items.ItemError:
            return None
    return os.path.join(data_dir, rel)


def rendered(name: str) -> bool:
    """Whether view ``name``'s renderer has landed (``items.views.VIEWS``)."""
    from .items import views
    return views.VIEWS[name][1] is not None


def view_doc(data_dir: str, name: str, code: str) -> dict:
    """View ``name`` as its renderer makes it from the items and heads present now ({} when it lists
    nothing), so a view file that is missing or stale never hides a live item. A catalog whose
    renderer has not landed is still its file ({} when there is none). Unreadable: ``code``."""
    from .items import views
    if not rendered(name):
        doc = _read_or(view_path(data_dir, name), {}, code)
    else:
        try:
            data = views.render(data_dir, name)
            doc = {} if data is None else json.loads(data)
        except (ValueError, RuntimeError) as e:
            raise TutorialError(code, f"the {name} view cannot be rendered: {e}")
    if not isinstance(doc, dict):
        raise TutorialError(code, f"the {name} view is not a catalog")
    return doc


def stored_runs(data_dir: str) -> list:
    """The stored runs' rows, as the ``rindex`` view lists them (rendered from the run items)."""
    runs = view_doc(data_dir, "rindex", "rindex_unreadable").get("runs")
    return [r for r in runs if isinstance(r, dict)] if isinstance(runs, list) else []


def _read_or(path: str, absent, code: str):
    """``path``'s JSON; ``absent`` when there is no file; any other failure refuses ``code``."""
    try:
        return read_json(path)
    except FileNotFoundError:
        return absent
    except (OSError, ValueError) as e:
        raise TutorialError(code, f"{path} is unreadable: {e}")


def _tindex(data_dir: str) -> dict:
    idx = view_doc(data_dir, "tindex", "tindex_unreadable")
    return {key: [r for r in idx.get(key) or [] if isinstance(r, dict)] for key in ("kernels", "tdiffs")}


def _patches(workdir: str, name: str) -> dict:
    path = os.path.join(workdir, name, "patches.json")
    pj = _read_or(path, {"stack": [], "patches": {}}, "patches_unreadable")
    if not isinstance(pj.get("stack"), list) or not isinstance(pj.get("patches"), dict):
        raise TutorialError("patches_unreadable",
                            f"{path} is not a patches@2 file (stack + patches)")
    return pj


def _catalog_index(data_dir: str, name: str):
    """``(the current version's id or None, version descriptors by id)`` of the state's version catalog of ``name``
    and its twin."""
    from . import serve  # noqa: F401  (versions imports serve: load it first)
    from .versions import alias_descriptor, catalog_versions
    desc = alias_descriptor(data_dir, f"{name}.json")
    descriptors = catalog_versions(data_dir, artifacts=(name, twin_name(name)))
    by_id = {v['id']: v for v in descriptors}
    if desc is not None:
        by_id[desc['id']] = desc
    return (desc['id'] if desc is not None else None), by_id


def stated_ref_id(data_dir: str, workdir: str, name: str) -> Optional[str]:
    """The version id of the reference ``name``'s current build states (versions.stated_reference), as a compare
    against it names it: the twin's build, or the twin's patch when the reference is that patch. None when it has
    not been built for the current build."""
    from . import serve  # noqa: F401  (versions imports serve: load it first)
    from .versions import stated_reference
    got = stated_reference(data_dir, workdir, name)
    return got[1].get("id") if got is not None else None


def build_identity(data_dir: str, workdir: str, name: str) -> dict:
    """What is built for artifact ``name`` now: the current version and its hashes, the
    active patch (0 for none) and the patched build's identity, and the no-SASS reference
    its source states, if it is built for the current build (stated_ref_id). Refuses when
    the artifact is not built."""
    vid, by_id = _catalog_index(data_dir, name)
    desc = by_id.get(vid) if vid else None
    if not desc:
        raise TutorialError(
            "not_built", f"artifact {name!r} is not built in {data_dir}",
            hint="recompile it first (and inline_sass and the plan): `bake` and "
                 "scripts/install_tutorial.py do the whole sequence")
    hashes = desc.get("hashes") or {}
    pj = _patches(workdir, name)
    top = pj["stack"][-1] if pj["stack"] else 0
    out = {"name": name, "version_id": vid,
           "arch": (desc.get("target") or {}).get("arch") or hashes.get("arch"),
           "source_sha256": hashes.get("source_sha256"),
           "artifact_sha256": hashes.get("artifact_sha256"),
           "base_cubin_sha256": hashes.get("cubin_sha256"),
           "patch_id": int(top), "patch_kind": None,
           "cubin_sha256": hashes.get("cubin_sha256"),
           "function_sass_sha256": hashes.get("function_sass_sha256"),
           "ref_version_id": None, "ref_artifact_sha256": None}
    if top:
        rec = pj["patches"].get(str(top)) or {}
        if rec.get("base_cubin_sha256") != out["base_cubin_sha256"]:
            raise TutorialError(
                "stale_patch",
                f"{name}: the active patch p{top} is of another build (its base "
                f"cubin {str(rec.get('base_cubin_sha256'))[:12]} is not the "
                f"current {str(out['base_cubin_sha256'])[:12]})",
                hint="run inline_sass again on the current build")
        out["patch_kind"] = rec.get("kind")
        out["cubin_sha256"] = rec.get("sha256")
        pdesc = by_id.get(rec.get("version_id")) if rec.get("version_id") else None
        out["function_sass_sha256"] = ((pdesc or {}).get("hashes") or {}).get(
            "function_sass_sha256")
    rvid = stated_ref_id(data_dir, workdir, name)
    rdesc = by_id.get(rvid) if rvid else None
    tws = _twin_shas(data_dir, name, out["source_sha256"]) if rdesc else set()
    # a twin of another source, or of one that cannot be stated: as if none were built
    if rdesc and (rdesc.get("hashes") or {}).get("source_sha256") in tws:
        out["ref_version_id"] = rvid
        out["ref_artifact_sha256"] = (rdesc.get("hashes") or {}).get("artifact_sha256")
    return out


def recorded_toolchain(data_dir: str, name: str, version_id: Optional[str] = None) -> dict:
    """``{release, compiler}`` that a build names in its version descriptor's ``build`` block: the
    nvcc release that built it (``build.toolchain.nvcc``, such as "13.4") and the compiler that ran
    (``build.compiler.used``, "nvcc" or "nvrtc"). The build is ``version_id``, else the current
    build of ``name``. A version id is read wherever the store
    keeps it, as a compare run loads its reference (``serve/run/prepare.py:_reference_version``:
    the kernel's, its twin's, then any artifact's). A derived version (an inline SASS apply, lineage
    ``parent_id``) has no build block of its own, so its parents are read up to the first one that
    has one. Each is None when no descriptor says."""
    from .versions import descriptor_of
    current, by_id = _catalog_index(data_dir, name)

    def lookup(v):
        if not isinstance(v, str) or not v:
            return None
        return by_id.get(v) or next((d for d in (descriptor_of(data_dir, v, kernel=k)
                                                 for k in (name, twin_name(name), None)) if d), None)
    vid = version_id or current
    desc, seen = lookup(vid), set()
    while isinstance(desc, dict) and not isinstance(desc.get("build"), dict) and desc.get("id") not in seen:
        seen.add(desc.get("id"))
        lineage = desc.get("lineage") if isinstance(desc.get("lineage"), dict) else {}
        desc = lookup(lineage.get("parent_id"))
    build = desc.get("build") if isinstance(desc, dict) else None
    build = build if isinstance(build, dict) else {}
    tc, comp = build.get("toolchain"), build.get("compiler")
    release = tc.get("nvcc") if isinstance(tc, dict) else None
    used = comp.get("used") if isinstance(comp, dict) else None
    return {"release": release if isinstance(release, str) and release else None,
            "compiler": used if isinstance(used, str) and used else None}


def check_recorded_toolkit(name: str, built: dict, host: dict, rebuild_hint: Optional[str] = None) -> None:
    """Refuse unless the manifest's ``toolkit`` (``host``, this host's tool lines) names the
    toolkit that built a build whose captures the bundle ships (``built``, :func:`recorded_toolchain`;
    ``name`` says which build, the kernel or its reference twin). The descriptor names an nvcc
    release only, and an NVRTC build names no NVRTC release at all, so the build number in the
    manifest comes from this host's nvcc once its release is the build's. ``rebuild_hint`` replaces
    the mismatch's hint (a twin is put right by building the kernel and then its reference again here)."""
    if built["compiler"] != "nvcc":
        raise TutorialError(
            "toolkit_unknown",
            f"{name}: the recording's build names {built['compiler'] or 'no compiler'} as its "
            "compiler, so it cannot say which toolkit built it (only an nvcc build records its release)",
            hint="build the kernel with the compiler nvcc (KSCOPE_NVRTC=off on the recording serve), "
                 "capture again and record")
    if not built["release"]:
        raise TutorialError(
            "toolkit_unknown",
            f"{name}: the recording's build names no nvcc release (build.toolchain.nvcc), so it "
            "cannot say which toolkit built it",
            hint="rebuild the kernel on the recording serve, capture again and record")
    m = re.search(r"release (\d+\.\d+)", str(host.get("nvcc") or ""))
    if not m or m.group(1) != built["release"]:
        raise TutorialError(
            "toolkit_mismatch",
            f"{name}: the recording was built with nvcc {built['release']}, and this host's nvcc is "
            f"{m.group(1) if m else 'unreadable'}, so the manifest cannot name the build's toolkit",
            hint=rebuild_hint or f"record where CUDA_BIN holds the nvcc {built['release']} that built the recording")


def twin_versions(got: Dict[str, dict], name: str, stated: Optional[str]) -> set:
    """The reference versions whose captures ``got`` (:func:`pick_captures`) ships: the twin's CUDA
    value trace (a row of ``name``'s twin), every ``ref_version_id`` a picked row names (a compare
    run's verdict and original cubin, timed or not, against the twin or any version the run named),
    and the twin ``stated`` (the reference the current build states, build_identity's
    ``ref_version_id``) for the ``ref`` timing payload, which ships only when it is that twin's. A
    compare run with no ``ref_version_id`` compared a patch with the kernel's own base build, so it
    names no reference. A block trace names none either, because both its sides are the kernel's
    rows and its reference side is compiled at capture time. None in the set stands for a ``ref``
    payload with no stated twin."""
    twin, out = twin_name(name), set()
    for g in got.values():
        r = g.get("row") if isinstance(g, dict) else None
        if not isinstance(r, dict):
            continue
        if r.get("artifact") == twin:
            out.add(r.get("version_id"))
        if r.get("ref_version_id"):
            out.add(r["ref_version_id"])
    if any(role == "ref" for role, _data in (got.get("timing") or {}).get("blobs") or []):
        out.add(stated)
    return out


def seeded_captures(got: Dict[str, dict]) -> List[str]:
    """The kinds among ``got`` (:func:`pick_captures`) whose row was seeded from a shipped
    recording rather than captured on this recording's GPU (it carries ``seeded``, rule 4)."""
    def seeded(row) -> bool:
        return isinstance(row, dict) and (bool(row.get("seeded")) or any(
            isinstance(row.get(side), dict) and row[side].get("seeded") for side in ("a", "b", "tdiff")))
    return [kind for kind in KINDS if kind in got and seeded(got[kind].get("row"))]


def _twin_shas(data_dir: str, name: str, source_sha256: Optional[str]) -> set:
    """The sha256s of the no-SASS reference twins the current source gives (own_twin_shas),
    or none when they cannot be stated, so a recorded twin matches nothing: fail closed."""
    try:
        src, files, _art = artifact_source(data_dir, name)
    except (OSError, ValueError):
        return set()
    one_file = not files or (len(files) == 1 and isinstance(files[0], dict)
                             and files[0].get("path") == f"{name}.cu")
    if not isinstance(src, str) or not one_file or \
            sha256_hex(src.encode("utf-8")) != source_sha256:
        return set()
    return own_twin_shas(src, name)


def own_twin_shas(src: str, name: str) -> set:
    """The sha256s of the twins ``src`` gives that are its own: today's, and the one built before the reported case,
    which blanked block heads with spaces, because an install keeps that twin until its next build. An
    unchanged tutorial nobody rebuilds keeps it for good, so the second can go only once something rebuilds
    those twins. A twin of a block written on one line, built between the reported case and 2026-11-19, had its
    head's last line blanked at its width (rewrite._blank_head); where that differs from both forms above
    it matches nothing here, so it fails closed."""
    return {twin_source_sha(src, name, old_blank=old) for old in (False, True)} - {None}


def twin_source_sha(src: str, name: str, old_blank: bool = False) -> Optional[str]:
    """sha256 of the reference twin source ``src`` gives (the ``__ref__`` branches when it
    states them, as the serve builds them, else the no-SASS twin), or None on a refusal.
    ``old_blank`` gives the no-SASS twin as built before the reported case (rewrite_reference)."""
    if states_its_ref(src):
        from .inline_sass import ref_blocks
        tw = ref_blocks.side_str(src, "ref", file_label=f"{name}.cu", compact=True)
        return sha256_hex(tw.encode("utf-8"))
    try:
        from .inline_sass.rewrite import rewrite_reference
        rr = rewrite_reference(src.encode("utf-8"), file_label=f"{name}.cu", strict=False, old_blank=old_blank)
    except Exception:
        return None
    if not rr.eligible:
        return None
    tw = rr.reference if rr.reference is not None else src
    return sha256_hex(tw if isinstance(tw, (bytes, bytearray)) else tw.encode("utf-8"))


def _newest(rows: Iterable[dict]) -> Optional[dict]:
    """The newest of catalog rows kept in append order (the serve's rule)."""
    rows = list(rows)
    return rows[-1] if rows else None


def scrub_row(row: dict) -> dict:
    """A catalog row as it ships, minus who ran it and where its files lived."""
    out = {k: v for k, v in row.items() if k not in _HOST_LOCAL_KEYS}
    if isinstance(out.get("plan"), dict):
        out["plan"] = {k: v for k, v in out["plan"].items() if k != "dir"}
    if out.get("kind") == "profile":
        # the .ncu-rep is not shipped (large, ncu-only): the row says so, and keeps nothing of where the report lived
        # (a volume-staged report's KernelBox artifact id, its download route, its hash)
        def gone(report: dict) -> dict:
            return {"requested": report.get("requested"), "stored": False, "filename": None, "bytes": None,
                    "why": _NO_REPORT}
        if isinstance(out.get("report"), dict):
            out["report"] = gone(out["report"])
        if isinstance(out.get("profile"), dict) and \
                isinstance(out["profile"].get("report"), dict):
            out["profile"] = {**out["profile"], "report": gone(out["profile"]["report"])}
        # a guest's first kernel is shown in the door's preview, whose snapshot would refuse the profile: the raw
        # metrics table leaves out the few counters whose names are long runs, and no tile reads one of them
        if isinstance(out.get("profile"), dict) and isinstance(out["profile"].get("metrics"), dict):
            out["profile"] = {**out["profile"], "metrics": {
                k: v for k, v in out["profile"]["metrics"].items() if not _LONG_RUN.search(str(k))}}
        # a per-line page that did not store says only that: its reason may quote the failed read of the report's
        # KernelBox artifact by its id
        if isinstance(out.get("source"), dict) and out["source"].get("stored") is not True:
            out["source"] = {"requested": out["source"].get("requested"), "stored": False}
    return out


def bench_ledger_entries(workdir: str, name: str) -> list:
    """The entries of artifact ``name``'s bench ledger ([] when it has none); raises when it
    is unreadable."""
    from .serve.ledger_ops import load_bench_ledger
    return load_bench_ledger(workdir, name)["entries"]


def _power_shipped(doc: dict) -> dict:
    """A power payload cut to what power_get answers from it (serve/power_ops.py): a phased entry's
    item, order and its block's schema, settings and interval table, and a raw entry's item and series.
    The rest stays on the recording host: a phased block's ``conditions`` (the driver, power limits and
    every process on the recording GPU, which on a shared box are other people's) and ``dev``, and a
    copied series' KernelBox artifact."""
    def entry(e: dict) -> dict:
        if "block" in e:
            block = e.get("block") if isinstance(e.get("block"), dict) else {}
            return {"item": e.get("item"), "order": e.get("order"),
                    "block": {k: block[k] for k in ("schema", "settings", "intervals") if k in block}}
        return {"item": e.get("item"), "body": e.get("body")}
    return {**{k: doc[k] for k in ("schema", "kind", "run_id", "name") if k in doc},
            "entries": {side: {rnd: entry(e) for rnd, e in rounds.items() if isinstance(e, dict)}
                        for side, rounds in doc["entries"].items() if isinstance(rounds, dict)}}


def power_payloads(data_dir: str, run_id: str, sampled: bool = False) -> List[Tuple[str, dict]]:
    """``[(role, document)]`` of stored run ``run_id``'s power payloads (serve/power_store.py): its
    phased interval table (``phased``) and its raw power series (``power_raw``), each when the run
    kept one. A series still on KernelBox has no payload until the serve copies it, so a run whose series
    the serve's copy ledger names as pending (power_ledger.run_series), or a ``sampled`` phased run (its
    ledger entry's power state, and a phased run always reads its raw series) with no series yet, is
    refused rather than shipped without one: the recorder waits for the copy. A series whose copy failed
    is refused too, since power_get would answer 404 for it on every seeded run."""
    import gzip
    from . import power_ledger
    from .items import run_payloads
    out = []
    for role in run_payloads.POWER_ROLES:
        item = run_payloads.newest(data_dir, run_id, role)
        if item is None:
            continue
        try:
            with open(run_payloads.file_path(data_dir, item), "rb") as f:
                doc = json.loads(gzip.decompress(f.read()))
        except (OSError, EOFError, ValueError) as e:
            raise TutorialError("bad_power_payload", f"run {run_id}'s {role} payload cannot be read: {e}")
        if not (isinstance(doc, dict) and doc.get("kind") == role and doc.get("run_id") == run_id
                and isinstance(doc.get("entries"), dict)):
            raise TutorialError("bad_power_payload", f"run {run_id}'s {role} payload is not its own document")
        if doc.get("failed") or doc.get("withheld"):
            # a failed copy names the boundary that held the series, and a withheld run has no times to ship
            raise TutorialError("bad_power_payload", f"run {run_id}'s {role} payload is "
                                f"{'withheld' if doc.get('withheld') else 'a failed copy'}",
                                hint="time the kernel again with Power on")
        out.append((role, _power_shipped(doc)))
    roles = [role for role, _doc in out]
    if run_payloads.POWER_RAW not in roles:
        # a series still on KernelBox, or one whose copy failed, is named by the serve's ledger whether or not
        # the run was phased (bench.power "raw" with phased timing off keeps no phased table)
        led = power_ledger.run_series(data_dir, run_id)
        if led is not None and led["state"] == "failed":
            raise TutorialError("bad_power_payload", f"run {run_id}'s raw power series could not be copied from "
                                f"KernelBox: {led.get('why') or 'the copy failed'}",
                                hint="time the kernel again with Power on")
        if (led is not None and led["state"] == "pending") or (sampled and run_payloads.PHASED in roles):
            raise TutorialError("power_raw_pending", f"run {run_id}'s raw power series is not in the store yet",
                                hint="wait for the serve to copy it from KernelBox (power_get part \"series\" "
                                     "answers 200), then record again")
    return out


def pick_captures(data_dir: str, workdir: str, ident: dict, function: str) -> Dict[str, dict]:
    """``{kind: {"row": ..., "files": [(role, data_dir-relative path)], ...}}``: the newest
    ok row of each kind of the current build's version and patch."""
    name = ident["name"]
    runs = stored_runs(data_dir)
    got: Dict[str, dict] = {}

    def of_kind(kind, extra=lambda r: True):
        return _newest(r for r in runs if r.get("kind") == kind and r.get("ok") is True
                       and r.get("artifact") == ident["name"] and r.get("function") == function
                       and r.get("version_id") == ident["version_id"]
                       and r.get("patch_id") == ident["patch_id"] and extra(r))
    try:
        ledger = [e for e in bench_ledger_entries(workdir, name)
                  if isinstance(e, dict) and e.get("function") == function
                  and e.get("version_id") == ident["version_id"]]
    except Exception as e:
        raise TutorialError("ledger_unreadable", f"{name}: bench ledger: {e}")
    # this build's own timed side: a plain run or a judged-right one, never a failed one
    entries = [e for e in ledger if e.get("side") != "ref"
               and e.get("outcome") in ("ran", "pass")
               and e.get("patch_id") == ident["patch_id"]]
    benched = {e.get("run_id") for e in entries}
    run = of_kind("sassrun", lambda r: r.get("cubin_sha256") == ident["cubin_sha256"]
                  and r.get("id") in benched) \
        or of_kind("sassrun", lambda r: r.get("cubin_sha256") == ident["cubin_sha256"])
    if run:
        got["run"] = {"row": run, "files": []}
    prof = of_kind("profile", lambda r: isinstance(r.get("profile"), dict)
                   and r.get("cubin_sha256") == ident["cubin_sha256"])
    if prof:
        src = prof.get("source") if isinstance(prof.get("source"), dict) else {}
        files = []
        if src.get("stored") and isinstance(src.get("filename"), str):
            files.append(("source", _page_ref(prof["id"], src["filename"])))
        got["profile"] = {"row": prof, "files": files}
    kt = of_kind("ktime", lambda r: isinstance(r.get("ktime_file"), str))
    if kt:
        got["ktime"] = {"row": kt, "files": [("doc", kt["ktime_file"])]}
    st = of_kind("sasstrace", lambda r: isinstance(r.get("sasstrace_file"), str)
                 and isinstance(r.get("records_file"), str))
    if st:
        got["sasstrace"] = {"row": st, "files": [("doc", st["sasstrace_file"]),
                                                  ("records", st["records_file"])]}
    # the ledger entry of the shipped run; a run with no entry ships without timing
    entry = None if not run else _newest(e for e in entries if e.get("run_id") == run["id"])
    if entry:
        got["timing"] = {"row": entry, "files": []}
        # a compare against the pinned reference twin timed the twin in the same dispatch:
        # its entry ships beside this one (payload "ref") when the twin is current
        ref = _newest(e for e in ledger if e.get("side") == "ref"
                      and e.get("run_id") == run["id"] and ident.get("ref_version_id")
                      and e.get("ref_version_id") == ident["ref_version_id"])
        blobs = [("ref", json_bytes(scrub_row(ref)))] if ref else []
        # the run's Power card: its phased interval table and raw power series ship whole, so the
        # seeded run draws the card with no GPU (payloads "phased" and "power_raw")
        sampled = (entry.get("power") or {}).get("state") == "sampled"
        blobs += [(role, json_bytes(doc)) for role, doc in power_payloads(data_dir, run["id"], sampled)]
        if blobs:
            got["timing"]["blobs"] = blobs
    tidx = _tindex(data_dir)

    def value_trace(art, vid):
        return _newest(r for r in tidx["kernels"]
                       if r.get("artifact") == art and r.get("version_id") == vid
                       # a C++ kernel's row names its mangled symbol beside its plain name (serve/run/trace.py)
                       and function in (r.get("kernel"), r.get("symbol"))
                       and not r.get("block_trace") and isinstance(r.get("file"), str))
    # the CUDA value trace of the pinned reference twin, else of the artifact
    tr = (value_trace(twin_name(name), ident["ref_version_id"])
          if ident.get("ref_version_id") else None) \
        or value_trace(name, ident["version_id"])
    if tr:
        got["trace"] = {"row": tr, "files": [("trace", tr["file"])]}
    by_id = {r.get("id"): r for r in tidx["kernels"]}
    td = _newest(t for t in tidx["tdiffs"]
                 if t.get("kind") == "block_trace" and t.get("artifact") == name
                 and t.get("version_id") == ident["version_id"]
                 and t.get("a") == function and isinstance(t.get("file"), str)
                 and (by_id.get(t.get("a_trace_id")) or {}).get("block_trace")
                 and (by_id.get(t.get("b_trace_id")) or {}).get("block_trace"))
    if td:
        a, b = by_id[td["a_trace_id"]], by_id[td["b_trace_id"]]
        got["btrace"] = {"row": {"a": a, "b": b, "tdiff": td},
                         "files": [("a", a["file"]), ("b", b["file"]),
                                   ("tdiff", td["file"])]}
    return got


# a JSON string that is a URL: live boundary endpoints ride in provenance blocks
_URL_STR_RE = re.compile(rb'"[A-Za-z][A-Za-z0-9+.-]*://[^"\\]*"')
URL_RE = re.compile(rb'[A-Za-z][A-Za-z0-9+.-]*://[A-Za-z0-9]')
REDACTED_URL = "<url: not shipped>"
# a GPU's UUID names one physical card: the bundle keeps the model, never the card
_UUID_KEY_RE = re.compile(rb'("(?:uuid|gpu_uuid)"\s*:\s*)"[^"\\]*"')
UUID_RE = re.compile(rb'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-'
                      rb'[0-9a-fA-F]{4}-[0-9a-fA-F]{12}')
REDACTED_UUID = "<gpu uuid: not shipped>"
# ktime_digest.gpu_identity tags a board "<device> <first UUID group>": the bundle drops
# every group the recording's uuids name from such tags, nowhere else
_UUID_VALUE_RE = re.compile(rb'"(?:uuid|gpu_uuid)"\s*:\s*"(?:GPU-)?([0-9a-fA-F]{8})-')
_PINNED_TYPE_RE = re.compile(rb'("gpu_type(?:_requested)?"\s*:\s*")([^"\\!]+)!"')
# a capture names the boundary that ran it and the serve that asked. A box's own boundary is named after the box,
# so every boundary ships as "local" and every agent as the product's own name. Three exact words stay: "modal",
# and the phased timer's "event" and "side_marker", where the key names a timing method and not a box
_BOUNDARY_KEY_RE = re.compile(rb'("boundary"\s*:\s*)"(?!(?:modal|event|side_marker)")[^"\\]*"')
_AGENT_KEY_RE = re.compile(rb'("agent"\s*:\s*)"[^"\\]*"')
# the recorder's endpoint by its keyed digest (saved_endpoint.py), which names the recording
# install's KernelBox, as a record's field and as the words a saved error names it by: the field
# ships as null and the words without the digest, and tutorial.check_no_host_data refuses either left
# a Modal object's id (a function call fc-..., a container ta-..., an app ap-...): two letters, a dash and a 26-letter
# ULID. It names one call or container of the recording account, so it ships as "<redacted>", as measured/ does
MODAL_ID_RE = re.compile(rb'\b(?:fc|ta|ap|fu|im|in|sb)-[0-9A-Z]{26}\b')
_MODAL_ID_STR_RE = re.compile(rb'"' + MODAL_ID_RE.pattern + rb'"')
_ENDPOINT_ID_KEY_RE = re.compile(rb'("endpoint_id"\s*:\s*)"[^"\\]*"')
_ENDPOINT_WORDS_RE = re.compile(saved_endpoint.WORDS_RE.pattern.encode())
ENDPOINT_ID_RE = re.compile(rb'"endpoint_id"\s*:\s*"|' + _ENDPOINT_WORDS_RE.pattern)


def board_groups(data: bytes) -> set:
    """The first UUID groups of the boards ``data``'s uuid values name."""
    return {m.group(1) for m in _UUID_VALUE_RE.finditer(data)}


def capture_boards(doc, where: str) -> List[Tuple[str, Optional[str], Optional[str]]]:
    """``(where, gpu_type, device_name)`` of every board a capture names: any object with a
    ``device_name``, typed by its own or the nearest enclosing ``gpu_type_requested`` /
    ``gpu_type``."""
    out: List[Tuple[str, Optional[str], Optional[str]]] = []

    def walk(o, path, gt):
        if isinstance(o, dict):
            here = next((o[k] for k in ("gpu_type_requested", "gpu_type")
                         if isinstance(o.get(k), str) and o[k].strip()), gt)
            dev = o.get("device_name")
            if isinstance(dev, str) and dev.strip():
                out.append((path or where, here, dev.strip()))
            for k, v in o.items():
                if isinstance(v, (dict, list)):
                    walk(v, f"{path or where}.{k}", here)
        elif isinstance(o, list):
            for v in o[:4096]:
                walk(v, path, gt)
    walk(doc, "", None)
    return out


class BoardCatalogUnavailable(Exception):
    """KernelBox's GPU catalog cannot be read: the board guard refuses."""


def _catalog_boards(gpu_type: Optional[str]) -> set:
    """The boards the GPU catalog names for ``gpu_type``: an old spelling (a recording's "H100!")
    is the type it names now, a fallback list ("B200,H100") any candidate's. Empty when it names
    none."""
    if not gpu_type or not gpu_type.strip():
        return set()
    try:
        from kerneltools import gpu_catalog
    except ImportError as e:
        raise BoardCatalogUnavailable(f"KernelBox's GPU catalog is not importable here ({e})")
    out = set()
    for cand in gpu_type.split(","):
        cand = cand.strip().rstrip("!").strip()
        if not cand:
            continue
        try:
            facts = gpu_catalog.device_facts(gpu_type=cand) or {}
        except Exception as e:            # noqa: BLE001 - an unreadable catalog never passes a board
            raise BoardCatalogUnavailable(f"KernelBox's GPU catalog failed for {cand!r}: "
                                          f"{type(e).__name__}: {e}")
        v = (facts.get("device_name") or {}).get("value")
        if not (isinstance(v, str) and v.strip()):
            return set()                  # a candidate the catalog names no board for: no expectation
        out.add(v.strip())
    return out


def board_problems(seen, gpu: Optional[dict] = None) -> List[str]:
    """Why a recording's captures are not all from the board its label names (empty: they
    are). Modal's plain "H100" pool, which recordings made before 2026-10-31 asked for, also
    handed out H200s. ``seen``: :func:`capture_boards`'
    tuples; ``gpu``: the recording's ``{gpu_type, device_name, board}``."""
    out = []
    gpu = gpu if isinstance(gpu, dict) else {}
    # the recorder's board, read from the boundary that ran it (a local box serves its own
    # board, where the static catalog names Modal's), is the one every capture must be
    rboard = gpu.get("board") if isinstance(gpu.get("board"), str) and gpu["board"].strip() else None
    if rboard and not (isinstance(gpu.get("board_source"), str) and gpu["board_source"].strip()):
        out.append(f"the recording names its board {rboard} but no board_source (where it was read)")
    try:
        for where, gt, dev in seen:
            t = gt or gpu.get("gpu_type")
            want = {rboard.strip()} if rboard else _catalog_boards(t)
            if want and dev.lower() not in {w.lower() for w in want}:
                out.append(f"{where} ran on {dev}, not the {t} board ({', '.join(sorted(want))})")
        devs = sorted({dev for _, _, dev in seen}, key=str.lower)
        if len({d.lower() for d in devs}) > 1:
            out.append(f"the captures ran on more than one board: {', '.join(devs)}")
        # a recording labelled with another GPU type would pick another GPU's numbers
        def _t(x):
            return x.strip().rstrip("!").strip().lower() if isinstance(x, str) and x.strip() else None
        label_t = _t(gpu.get("gpu_type"))
        cap_ts = sorted({_t(gt) for _, gt, _ in seen if _t(gt)})
        if label_t and cap_ts and any(c != label_t for c in cap_ts):
            out.append(f"the recording is labelled {gpu.get('gpu_type')}, its captures asked "
                       f"for {', '.join(cap_ts)}")
        label_dev = gpu.get("device_name") if isinstance(gpu.get("device_name"), str) else None
        if label_dev and devs and {d.lower() for d in devs} != {label_dev.strip().lower()}:
            out.append(f"the recording is labelled {label_dev}, its captures ran on {', '.join(devs)}")
        label_want = ({rboard.strip()} if rboard else
                      _catalog_boards(gpu.get("gpu_type")) if isinstance(gpu.get("gpu_type"), str) else set())
        if label_want and devs and any(d.lower() not in {w.lower() for w in label_want} for d in devs):
            out.append(f"the recording is labelled {gpu.get('gpu_type')} ({', '.join(sorted(label_want))}), "
                       f"its captures ran on {', '.join(devs)}")
    except BoardCatalogUnavailable as e:
        out.append(f"the board cannot be checked: {e}")
    return out


def redact_urls(data: bytes, groups=()) -> Tuple[bytes, int]:
    """``data`` (JSON bytes) with URL strings, ``uuid`` / ``gpu_uuid`` values, the board
    groups in tags, an old label's ``!`` ("H100!"), a box's name as its ``boundary`` or ``agent``, an
    ``endpoint_id`` and a Modal object's id redacted; everything else byte for byte. Live URLs and host names stay out of the repo, and the bundle is in the repo.
    Returns the URL count."""
    out, n = _URL_STR_RE.subn(json.dumps(REDACTED_URL).encode(), data)
    out = _UUID_KEY_RE.sub(lambda m: m.group(1) + json.dumps(REDACTED_UUID).encode(), out)
    # a recording's old "H100!" ships as "H100", the label that names the strict H100 now
    out = _PINNED_TYPE_RE.sub(rb'\1\2"', out)
    out = _BOUNDARY_KEY_RE.sub(rb'\1"local"', out)
    out = _AGENT_KEY_RE.sub(rb'\1"kscope"', out)
    out = _ENDPOINT_ID_KEY_RE.sub(rb'\1null', out)
    out = _MODAL_ID_STR_RE.sub(b'"<redacted>"', out)
    out = _ENDPOINT_WORDS_RE.sub(b"a KernelBox endpoint", out)
    for g in sorted(set(groups) | board_groups(data)):
        e = re.escape(g)
        out = re.sub(rb'("tag"\s*:\s*"[^"\\]*?) ' + e + rb'"', rb'\1"', out)
        out = re.sub(rb'(\[[A-Za-z][^\[\]"\\\n]{0,79}?) ' + e + rb'\]', rb'\1]', out)
    return out, n


def _tool_release(tool: str) -> Optional[str]:
    """``nvcc --version``'s release line(s), or None."""
    from .nvtools import tool_path
    try:
        out = subprocess.run([tool_path(tool), "--version"], capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [ln.strip() for ln in out.stdout.splitlines() if "release" in ln]
    return " ".join(lines) or None


def toolkit_versions() -> dict:
    return {t: _tool_release(t) for t in ("nvcc", "ptxas", "nvdisasm")}


def capture_label(kind: str, row: dict, gpu: dict) -> Tuple[str, dict]:
    dev = gpu.get("device_name") or gpu.get("gpu_type") or "a GPU"
    if kind == "timing":
        us = row.get("median_us")
        return (f"run timing: median {us:.2f} us over {row.get('n')} launches on {dev}"
                if isinstance(us, (int, float)) else f"run timing on {dev}",
                {"median_us": us, "n": row.get("n"), "cv": row.get("cv")})
    if kind == "run":
        return f"run on {dev}", {}
    if kind in ("ktime", "sasstrace"):
        return row.get("headline") or kind, {"headline": row.get("headline")}
    if kind == "trace":
        whose = " of the no-SASS reference twin" if is_twin(row.get("artifact")) else ""
        hang = row.get("hang_verdict") or ("deadlock" if row.get("deadlock") else None)
        return (f"CUDA value trace{whose} ({row.get('records')} records"
                + (f"; {str(hang).upper()}" if hang else "") + ")",
                {"records": row.get("records"), "hang_verdict": hang})
    if kind == "btrace":
        td = row["tdiff"]
        said = (td.get("verdict") or {}).get("text")
        verdict = said if said else "identical" if td.get("identical") else \
            f"{td.get('threads_diverged')} threads diverged"
        return (f"block trace, your SASS vs the reference: {verdict}",
                {"identical": td.get("identical")})
    if kind == "profile":
        s = row.get("ncu_summary") or {}
        bits = []
        if isinstance(s.get("duration_ns"), (int, float)):
            bits.append(f"{s['duration_ns'] / 1000:.1f} us")
        for k, w in (("compute_sm_pct", "SM"), ("dram_pct", "DRAM")):
            if isinstance(s.get(k), (int, float)):
                bits.append(f"{w} {s[k]:.1f} %")
        return "NCU profile" + (": " + ", ".join(bits) if bits else ""), {}
    return kind, {}


def check_part(part: str) -> str:
    if part in _FORBIDDEN_PARTS or not re.fullmatch(r"[A-Za-z0-9_.-]+", part):
        raise TutorialError("bad_member_name", f"{part!r} cannot be a bundle path component")
    return part


def tar_xz(members: List[Tuple[str, bytes]]) -> bytes:
    """A deterministic .tar.xz of ``members``: sorted, fixed metadata."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, data in sorted(members):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mtime = _TAR_MTIME
            ti.mode = 0o644
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            tf.addfile(ti, io.BytesIO(data))
    return lzma.compress(buf.getvalue(), format=lzma.FORMAT_XZ,
                         check=lzma.CHECK_CRC64,
                         preset=9 | lzma.PRESET_EXTREME)


def kernel_functions(kernel_dir: Path) -> List[str]:
    """The kernel's functions: one launch plan each, ``<function>.toml``."""
    return sorted(p.stem for p in Path(kernel_dir).glob("*.toml"))


def required_kinds(require, functions) -> Dict[str, Tuple[str, ...]]:
    """``require`` as ``{function: kinds}``: None (nothing), a list of kinds
    (every function), ``"all"`` (every kind, every function), or a dict."""
    if require is None:
        return {fn: () for fn in functions}
    if require == "all":
        return {fn: KINDS for fn in functions}
    if isinstance(require, dict):
        out = {fn: tuple(require.get(fn) or ()) for fn in functions}
        extra = sorted(set(require) - set(functions))
        if extra:
            raise TutorialError("bad_require", f"required kinds name unknown "
                                f"function(s) {extra}")
    else:
        out = {fn: tuple(require) for fn in functions}
    bad = sorted({k for ks in out.values() for k in ks} - set(KINDS))
    if bad:
        raise TutorialError("bad_require", f"unknown capture kind(s) {bad}; "
                            f"kinds are {list(KINDS)}")
    return out


def parse_require(values: Optional[List[str]]):
    """CLI spellings -> ``required_kinds``'s: ``all``, ``KIND`` (every function) or
    ``FUNCTION:KIND``, repeatable; None when nothing is required."""
    if not values:
        return None
    if "all" in values:
        return "all"
    per: Dict[str, List[str]] = {}
    every: List[str] = []
    for v in values:
        if ":" in v:
            fn, kind = v.split(":", 1)
            per.setdefault(fn, []).append(kind)
        else:
            every.append(v)
    if per and every:
        raise TutorialError("bad_require", "give --require KIND (every function) or "
                            "FUNCTION:KIND, not both")
    return per or every


def recorded_arches(kernel_dir) -> List[str]:
    root = Path(kernel_dir) / "recorded"
    return sorted(p.name for p in root.iterdir()
                  if (p / MANIFEST).is_file()) if root.is_dir() else []


def arch_number(arch: str) -> Optional[int]:
    m = re.fullmatch(r"sm_(\d+)[a-z]?", arch or "")
    return int(m.group(1)) if m else None


def _canonical(arch: Optional[str]) -> Optional[str]:
    return canonical_arch(arch or "", alias=True) or arch


def choose_arch(host_arch: Optional[str], recorded: List[str]) -> Optional[str]:
    """The recording to show on ``host_arch``: its own; else the nearest of the same
    compute-capability major, nearest minor first; else the nearest in the arch fleet's
    order. A tie goes to the newer arch. None when nothing is recorded."""
    if not recorded:
        return None
    if host_arch in recorded:
        return host_arch
    host = _canonical(host_arch)
    if host in recorded:
        return host
    hn = arch_number(host or "")
    hi = ALL_ARCHS.index(host) if host in ALL_ARCHS else len(ALL_ARCHS)

    def key(a):
        an = arch_number(a)
        if hn is not None and an is not None and an // 10 == hn // 10:
            return (0, abs(an - hn), -an)
        ai = ALL_ARCHS.index(a) if a in ALL_ARCHS else len(ALL_ARCHS)
        return (1, abs(ai - hi), -(an or 0))
    return sorted(recorded, key=key)[0]


def load_bundle(kernel_dir, arch: str) -> Tuple[dict, Dict[str, bytes]]:
    """The manifest and every member, each checked against its sha256."""
    d = Path(kernel_dir) / "recorded" / arch
    try:
        manifest = read_json(str(d / MANIFEST))
    except (OSError, ValueError) as e:
        raise TutorialError("bad_bundle", f"{d / MANIFEST}: {e}")
    if manifest.get("schema") != SCHEMA:
        raise TutorialError("bad_bundle", f"{d / MANIFEST} is "
                            f"{manifest.get('schema')!r}, not {SCHEMA}")
    raw = (d / ARCHIVE).read_bytes()
    if sha256_hex(raw) != (manifest.get("archive") or {}).get("sha256"):
        raise TutorialError("bad_bundle", f"{d / ARCHIVE} does not match its manifest")
    with tarfile.open(fileobj=io.BytesIO(lzma.decompress(raw)), mode="r:") as tf:
        members = {ti.name: tf.extractfile(ti).read() for ti in tf if ti.isfile()}
    for cap in manifest.get("captures") or []:
        for m in [cap] + list(cap.get("payloads") or []):
            data = members.get(m["member"])
            if data is None or sha256_hex(data) != m["sha256"]:
                raise TutorialError("bad_bundle", f"{m['member']}: missing or "
                                    "not the bytes the manifest names")
    return manifest, members


def archive_id(manifest: dict) -> Optional[str]:
    """A recording's identity in a seeded block: its archive sha256's first 16 hex digits."""
    sha = (manifest.get("archive") or {}).get("sha256") if isinstance(manifest, dict) else None
    return sha[:16] if isinstance(sha, str) and sha else None


def derived_id(prefix: str, n: int, *parts) -> str:
    return prefix + sha256_hex("|".join(map(str, (SCHEMA,) + parts)).encode())[:n]


def remap_ids(obj, idmap: dict):
    """Every string equal to a recorded id, replaced by this host's."""
    if isinstance(obj, dict):
        return {k: remap_ids(v, idmap) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap_ids(v, idmap) for v in obj]
    if isinstance(obj, str) and obj in idmap:
        return idmap[obj]
    return obj


def set_measured_here(data_dir: str, obj: dict, idmap: dict, local=(), *,
                      kernel: Optional[str] = None) -> None:
    """A seeded capture's ``measured_version_id``: the recording's id as this host knows
    it, else one of ``local``, kept only when that version's cubin hashes to the recorded
    ``cubin_sha256`` (another arch or tool chain builds other bytes). Each id is read as
    ``kernel``'s build (versions.version_item)."""
    if "measured_version_id" not in obj:
        return                                  # an older recording: as is
    from .versions import descriptor_of
    want = obj.get("cubin_sha256")
    first = idmap.get(obj["measured_version_id"], obj["measured_version_id"])
    obj["measured_version_id"] = None
    for vid in (first, *local):
        desc = descriptor_of(data_dir, vid, kernel=kernel) if isinstance(vid, str) and vid else None
        if want and ((desc or {}).get("hashes") or {}).get("cubin_sha256") == want:
            obj["measured_version_id"] = vid
            return


def trace_dump(t: dict) -> bytes:
    """A trace file as ``run.persist_trace`` serializes one."""
    return json.dumps(t, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def write_atomic(path, data: bytes, mode: int = 0o644) -> None:
    """Write ``path`` whole with the bits ``mode`` (rsi_core.io), so a reader never sees half a
    file. Unflushed: a tutorial's files come from its bundle again. The name stays, because the
    tutorial code calls it in many places and its tests stand in for it there."""
    _rio.atomic_write_bytes(os.fspath(path), data, mode=mode, create_mode=mode, fsync=False,
                            mkdir=True)


# Files the seed or an install may write over or remove: each step goes through directory fds
# that never follow a symlink, a file is judged by its bytes after it is moved aside within its
# directory (so nothing written to its name meanwhile is judged or lost), and a new file is
# linked into place, never renamed over something that appeared meanwhile.


def _dir_fd(root: str, rel_dir: str, make: bool = False) -> int:
    """An fd of the directory ``rel_dir`` under ``root``, each part opened without following
    a symlink (``make``: missing parts made)."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in [x for x in rel_dir.replace(os.sep, "/").split("/") if x not in ("", ".")]:
            if part == "..":
                raise OSError(f"{rel_dir!r} leaves {root}")
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            try:
                nfd = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                if not make:
                    raise
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o755, dir_fd=fd)
                nfd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nfd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _put_back(dfd: int, aside: str, name: str) -> None:
    """Return a file moved aside to its name, unless something new is there now (then it keeps
    the aside name: nothing is lost)."""
    try:
        os.link(aside, name, src_dir_fd=dfd, dst_dir_fd=dfd, follow_symlinks=False)
    except OSError:
        return
    with contextlib.suppress(OSError):
        os.unlink(aside, dir_fd=dfd)


def take_aside(root: str, rel: str, ok) -> tuple:
    """Move the file ``rel`` under ``root`` aside within its directory and judge the moved
    file's bytes with ``ok`` -> ``("absent", None, None)``, ``("kept", None, None)`` (no regular
    file of one link, or bytes ``ok`` refuses: put back) or ``("taken", dir fd, aside name)``,
    the caller then removing it or putting it back and closing the fd."""
    head, name = os.path.split(rel.replace("/", os.sep))
    try:
        dfd = _dir_fd(root, head)
    except FileNotFoundError:
        return ("absent", None, None)
    except OSError:
        return ("kept", None, None)
    aside = f".{name}.tutorial-aside-{os.getpid()}-{os.urandom(4).hex()}"
    try:
        os.rename(name, aside, src_dir_fd=dfd, dst_dir_fd=dfd)
    except FileNotFoundError:
        os.close(dfd)
        return ("absent", None, None)
    except OSError:
        os.close(dfd)
        return ("kept", None, None)
    try:
        fd = os.open(aside, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dfd)
        try:
            st = os.fstat(fd)
            chunks = []
            while True:
                b = os.read(fd, 1 << 20)
                if not b:
                    break
                chunks.append(b)
        finally:
            os.close(fd)
        if stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and ok(b"".join(chunks)):
            return ("taken", dfd, aside)
    except OSError:
        pass
    _put_back(dfd, aside, name)
    os.close(dfd)
    return ("kept", None, None)


def remove_if(root: str, rel: str, ok) -> bool:
    """Remove the file ``rel`` under ``root`` when ``ok`` passes its bytes -> whether it went."""
    state, dfd, aside = take_aside(root, rel, ok)
    if state != "taken":
        return False
    try:
        os.unlink(aside, dir_fd=dfd)
    finally:
        os.close(dfd)
    return True


def create_new(root: str, rel: str, data: bytes, mode: int = 0o644) -> bool:
    """Write the file ``rel`` under ``root`` only where nothing is -> False, writing nothing,
    when something is there or appears meanwhile."""
    head, name = os.path.split(rel.replace("/", os.sep))
    dfd = _dir_fd(root, head, make=True)
    try:
        # linked into place (overwrite=False), never renamed over what appeared meanwhile;
        # unflushed, as a tutorial's files come from its bundle again
        _rio.atomic_write_bytes(name, data, mode=mode, create_mode=mode, fsync=False,
                                overwrite=False, dir_fd=dfd)
    except FileExistsError:
        return False
    finally:
        os.close(dfd)
    return True


def put_data_file(cfg, rel: str, data: bytes, private: bool = False) -> None:
    """Write one data-dir file whole; ``private`` keeps it 0600 like the profile pages."""
    write_atomic(os.path.join(cfg.data_dir, rel), data, 0o600 if private else 0o644)


# the refusals the bake answers with a build for the recording's arch
FALLBACK_OPS = ("inline_sass", "inline_sass_ref", "ref_twin", "min_sm")


# the build record fields a tutorial's build.json may set (serve/launch_spec.py)
BUILD_FIELDS = ("nvcc_policy", "extra_flags")
# build.json fields that are the tutorial's own: ``own_recording_only`` arches show only a
# recording made on themselves, because their build runs another path (tma_ring: sm_120a's
# mma.sync against tcgen05 and wgmma)
TUTORIAL_FIELDS = ("min_sm", "min_sm_why", "own_recording_only", "own_recording_why")


def _build_json(kernel_dir) -> dict:
    p = Path(kernel_dir) / "build.json"
    if not p.is_file():
        return {}
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise TutorialError("bad_build", f"{p}: not JSON ({e})")
    known = set(BUILD_FIELDS) | set(TUTORIAL_FIELDS)
    extra = sorted(set(rec) - known) if isinstance(rec, dict) else ["(not an object)"]
    if extra:
        raise TutorialError("bad_build", f"{p}: unknown field(s) {extra}; "
                            f"a build.json takes {list(BUILD_FIELDS) + list(TUTORIAL_FIELDS)}")
    floor = rec.get("min_sm")
    if floor is not None and (isinstance(floor, bool) or not isinstance(floor, int) or floor <= 0):
        raise TutorialError("bad_build", f"{p}: min_sm must be a positive int (80 for sm_80)")
    if not isinstance(rec.get("min_sm_why", ""), str) or ("min_sm_why" in rec and floor is None):
        raise TutorialError("bad_build", f"{p}: min_sm_why is a phrase beside a min_sm")
    own, own_why = rec.get("own_recording_only"), rec.get("own_recording_why")
    if own is not None or own_why is not None:
        if not (isinstance(own, list) and own and all(isinstance(a, str) and a in ALL_ARCHS for a in own)
                and len(set(own)) == len(own)):
            raise TutorialError("bad_build", f"{p}: own_recording_only is a list of fleet arches "
                                f"({', '.join(ALL_ARCHS)}), each once")
        if not (isinstance(own_why, str) and own_why.strip()):
            raise TutorialError("bad_build", f"{p}: own_recording_only needs own_recording_why, "
                                "a phrase saying why no other arch's recording stands in")
    return rec


def kernel_build(kernel_dir) -> Optional[dict]:
    """The kernel's build record from its ``build.json``, or None for the serve's default."""
    return {k: v for k, v in _build_json(kernel_dir).items() if k in BUILD_FIELDS} or None


def min_sm(kernel_dir) -> Tuple[int, Optional[str]]:
    """``(floor, why)``: build.json's ``min_sm`` (0 = any) and what needs it."""
    rec = _build_json(kernel_dir)
    return int(rec.get("min_sm") or 0), rec.get("min_sm_why")


def below_floor(kernel_dir, arch: str) -> Optional[str]:
    """Why ``arch`` cannot build this tutorial (its ``min_sm``), else None."""
    floor, why = min_sm(kernel_dir)
    n = arch_number(arch or "")
    if not floor or n is None or n >= floor:
        return None
    return (f"it needs sm_{floor} or newer" + (f" ({why})" if why else "")
            + f"; this build targets {arch}")


def own_recording_only(kernel_dir) -> Tuple[frozenset, Optional[str]]:
    """``(arches, why)``: build.json's ``own_recording_only`` and why."""
    rec = _build_json(kernel_dir)
    return frozenset(rec.get("own_recording_only") or ()), rec.get("own_recording_why")


def standin_recordings(kernel_dir, host_arch: Optional[str],
                       recorded: Optional[List[str]] = None) -> List[str]:
    """The recordings that may be shown on ``host_arch``: an ``own_recording_only`` arch
    shows only its own, and its recording stands in for no other arch."""
    recorded = list(recorded_arches(kernel_dir) if recorded is None else recorded)
    own, _ = own_recording_only(kernel_dir)
    if not own:
        return recorded
    host = _canonical(host_arch)
    if host in own:
        return [a for a in recorded if a == host]
    return [a for a in recorded if a not in own]


def pick_recording(kernel_dir, host_arch: Optional[str]) -> Optional[str]:
    """The recording a host of ``host_arch`` is seeded with, or None."""
    return choose_arch(host_arch, standin_recordings(kernel_dir, host_arch))


# {why} is build.json's own_recording_why
NOT_RECORDED_HERE = "not recorded on this arch ({why}); build and run it yourself on a GPU"


def not_recorded_here(kernel_dir, host_arch: Optional[str]) -> Optional[str]:
    """Why a host of ``host_arch`` shows no recording of this tutorial (an
    ``own_recording_only`` arch with none recorded on it), else None."""
    own, why = own_recording_only(kernel_dir)
    host = _canonical(host_arch)
    if not own or host not in own or host in recorded_arches(kernel_dir):
        return None
    return NOT_RECORDED_HERE.format(why=" ".join(str(why).split()))


def states_its_ref(source: str) -> bool:
    """Whether ``source`` states its reference in ``__ref__`` blocks (docs/INLINE_SASS.md
    section 25): its reference is then built from them as ``<name>__ref``, and
    inline_sass_ref refuses it. A malformed block counts as none, so its build refuses it."""
    from .inline_sass import ref_blocks
    from .inline_sass.errors import InlineSassError
    try:
        return bool(ref_blocks.blocks(source.encode("utf-8")))
    except InlineSassError:
        return False


def twin_ops(source: str) -> List[str]:
    """The ops after recompile that build a tutorial's patch: inline_sass for a ``__sass__`` block. A source that
    states a reference (has_twin) has it built next by REF_STEP."""
    return ["inline_sass"] if "__sass__(" in source else []


#: The step that builds the reference a tutorial's source states, after its build and patch, without pinning it
#: (serve/ref_blocks_build.py:build_stated): ``(op, body)``, the body completed with the kernel's name.
REF_STEP = ("ref_set", {"_stated": True})


def ref_step_error(reply) -> Optional[str]:
    """Why REF_STEP's ``reply`` leaves the tutorial with no reference, or None: the words of its twin block when the
    twin did not build. The reply itself is ok then, since the kernel stands without its reference."""
    twin = (reply.get("ref_twin") or reply.get("ref_blocks")) if isinstance(reply, dict) else None
    if isinstance(twin, dict) and not twin.get("ok"):
        return str(twin.get("error") or twin)
    return None


def has_twin(source: str) -> bool:
    """Whether a build of ``source`` leaves a ``<name>__ref`` twin, which launches with the plans too: its
    ``__ref__`` blocks, or ``__sass__``/``__trace_diff__`` blocks that all carry an else."""
    if states_its_ref(source):
        return True
    if "__sass__(" not in source and "__trace_diff__(" not in source:
        return False
    try:
        from .inline_sass import driver as _drv
        rep = _drv.reference_twin(source)
    except Exception:                            # noqa: BLE001 — a refusal builds no twin
        return False
    return bool(rep.get("eligible") and rep.get("blocks"))


def offline_config(data_dir: str, workdir: str, arch: str):
    """An op config that compiles for ``arch`` and runs nothing."""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(workdir, exist_ok=True)
    from . import items
    items.ensure_work_layout(workdir)
    return read_config(data_dir, workdir, arch)


# a tutorial's first line: ``// TUTORIAL: tma_ring. <title>.`` or the legacy ``// TUTORIAL 1
# of 3 — softmax_rows: <title>.``. Place and count come from the tour: a header count goes
# stale, and editing a header forces a re-record (the source hash binds the recordings)
TUTORIAL_HEADER_RE = re.compile(r"TUTORIAL(?:\s+(\d+)\s+of\s+\d+\W+|:\s*)(\w+)\W+(.+?)\.?\s*$")


# the tutorial a fresh studio opens on: it shows nearly every pane
DEFAULT_KERNEL = "inline_sass_tour"


def is_recorded(kernel_dir) -> bool:
    return bool(recorded_arches(kernel_dir))


# ``recorded/unverified.json``: the shipped recordings wait for the release re-record (nothing is
# re-recorded before release), because the tracked source changed after them or because the compile
# toolkit moved since they were made; see TUTORIAL_BUNDLES.md, Seeding rule 7
UNVERIFIED_FILE, UNVERIFIED_SCHEMA = "unverified.json", "tutorial-unverified@2"
_NVCC_BUILD_RE = re.compile(r"\bV(\d+\.\d+\.\d+)\b")


def recording_nvcc(manifest) -> Optional[str]:
    """The nvcc build a recording was made with, such as "13.4.92" from its manifest's
    ``toolkit.nvcc`` banner line ("Cuda compilation tools, release 13.4, V13.4.92"), else None."""
    tk = manifest.get("toolkit") if isinstance(manifest, dict) else None
    m = _NVCC_BUILD_RE.search(str(tk.get("nvcc") or "")) if isinstance(tk, dict) else None
    return m.group(1) if m else None


def _text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def unverified_mark(kernel_dir) -> Optional[dict]:
    """``{rerecord, source_sha256?, why?, toolkit?}`` of the kernel's ``recorded/unverified.json``,
    or None without one. ``source_sha256`` and its ``why`` name the earlier source the shipped
    recordings were made from, kept seedable (labelled unverified) after an edit that left the code
    the same. ``toolkit: {nvcc, why}`` names the nvcc build (``recording_nvcc``) of recordings made
    with another toolkit than ``rsi_core.toolkit.VERSION``. A mark names at least one of the two,
    and a re-record drops what it made current (``settle_unverified``)."""
    p = Path(kernel_dir) / "recorded" / UNVERIFIED_FILE
    if not p.is_file():
        return None
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise TutorialError("bad_unverified", f"{p}: not JSON ({e})")
    ok = (isinstance(rec, dict) and rec.get("schema") == UNVERIFIED_SCHEMA
          and set(rec) <= {"schema", "rerecord", "source_sha256", "why", "toolkit"}
          and _text(rec.get("rerecord"))
          and ("source_sha256" in rec) == ("why" in rec)
          and ("source_sha256" in rec or "toolkit" in rec))
    if ok and "source_sha256" in rec:
        ok = (isinstance(rec["source_sha256"], str) and bool(re.fullmatch(r"[0-9a-f]{64}", rec["source_sha256"]))
              and _text(rec["why"]))
    if ok and "toolkit" in rec:
        tk = rec["toolkit"]
        ok = (isinstance(tk, dict) and set(tk) == {"nvcc", "why"} and isinstance(tk["nvcc"], str)
              and bool(re.fullmatch(r"\d+\.\d+\.\d+", tk["nvcc"])) and _text(tk["why"]))
    if not ok:
        raise TutorialError("bad_unverified",
                            f"{p}: want {{schema: {UNVERIFIED_SCHEMA!r}, rerecord, and source_sha256 (the "
                            "recorded source's sha256) with its why, or toolkit: {nvcc: the recording's nvcc "
                            "build, such as 13.4.92, why}, or both}")
    return {k: (dict(rec[k]) if k == "toolkit" else rec[k])
            for k in ("rerecord", "source_sha256", "why", "toolkit") if k in rec}


def earlier_source(kernel_dir, recorded_sha: str, built_sha: str) -> Optional[dict]:
    """The kernel's unverified mark when it lets a recording of ``recorded_sha`` stand for a
    build of ``built_sha``: the build is of the shipped ``<name>.cu`` and the mark names the
    recording's source as its earlier one. None otherwise; a build of any other source, an
    edited one included, never takes the earlier source's captures."""
    d = Path(kernel_dir)
    mark = unverified_mark(d)
    if not mark or recorded_sha == built_sha or mark.get("source_sha256") != recorded_sha:
        return None
    try:
        shipped = sha256_hex((d / f"{d.name}.cu").read_bytes())
    except OSError:
        return None
    return mark if built_sha == shipped else None


def toolkit_mark(kernel_dir, manifest) -> Optional[dict]:
    """``{nvcc, why}`` of the kernel's unverified mark when it names the nvcc build that made the
    recording ``manifest`` describes, else None."""
    tk = (unverified_mark(kernel_dir) or {}).get("toolkit")
    return tk if tk and tk["nvcc"] == recording_nvcc(manifest) else None


def owed_rerecords(kernel_dir) -> Dict[str, List[str]]:
    """What the release re-record still owes the kernel: ``{arch: [reason]}`` for each shipped
    recording of another source than the shipped ``<name>.cu``, or made with another nvcc build
    than the compile toolkit's (``rsi_core.toolkit.VERSION``). Empty when every recording is current."""
    d = Path(kernel_dir)
    try:
        shipped = sha256_hex((d / f"{d.name}.cu").read_bytes())
    except OSError:
        shipped = None
    out: Dict[str, List[str]] = {}
    for arch in recorded_arches(d):
        man = read_json(str(d / "recorded" / arch / MANIFEST))
        why = []
        if man.get("source_sha256") != shipped:
            why.append(f"recorded from source {str(man.get('source_sha256'))[:12]}, not the shipped one")
        nvcc = recording_nvcc(man)
        if nvcc != _toolkit.VERSION:
            why.append(f"recorded with nvcc {nvcc or '(unnamed)'}, not {_toolkit.VERSION}")
        if why:
            out[arch] = why
    return out


def settle_unverified(kernel_dir) -> Optional[dict]:
    """After a re-record (``tutorial.record``), drop each part of the kernel's unverified mark that
    no shipped recording has any more, and remove the file once nothing is left -> the mark that
    stays, or None. The earlier source stays while a recording of it ships, and the toolkit while a
    recording made with its nvcc build ships."""
    d = Path(kernel_dir)
    mark = unverified_mark(d)
    if not mark:
        return None
    mans = [read_json(str(d / "recorded" / a / MANIFEST)) for a in recorded_arches(d)]
    keep = dict(mark)
    if "source_sha256" in keep and not any(m.get("source_sha256") == keep["source_sha256"] for m in mans):
        del keep["source_sha256"], keep["why"]
    if "toolkit" in keep and not any(recording_nvcc(m) == keep["toolkit"]["nvcc"] for m in mans):
        del keep["toolkit"]
    path = d / "recorded" / UNVERIFIED_FILE
    if "source_sha256" not in keep and "toolkit" not in keep:
        path.unlink()
        return None
    if keep != mark:
        write_atomic(path, json_bytes({"schema": UNVERIFIED_SCHEMA, **keep}))
    return keep


# which tutorial set a state was offered, and the names it was offered


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def taken_reason(cfg, name: str) -> Optional[str]:
    """Why ``name`` (or its twin's) is already the user's in this state, else None."""
    from .serve.catalog_ops import catalogued
    from .versions import artifact_claimed
    cat = catalogued(cfg.data_dir)
    for n in (name, twin_name(name)):
        if artifact_claimed(cfg.data_dir, n):
            return f"kernel {n} exists"
        if n in cat:
            return f"the catalog lists {n}"
        if os.path.lexists(os.path.join(cfg.workdir, n)):
            return f"work/{n} exists"
    return None


#: the key every row the seed writes carries (a run, a trace, a block-trace diff, a timing
#: entry): the sha256 of the row's own content, so a later seed tells a row nobody changed
#: since, which it may replace or drop, from one somebody did, which it leaves
SEED_STAMP = "seeded_sha256"
# what the run catalog adds when it stores a row, and the stamp itself
_UNSTAMPED = ("created_at", "actor", SEED_STAMP)


def _seed_content_sha(row: dict) -> str:
    from .json_indent import json_sanitize
    body = {k: v for k, v in row.items() if k not in _UNSTAMPED}
    return sha256_hex(json.dumps(json_sanitize(body), sort_keys=True,
                                 separators=(",", ":")).encode("utf-8"))


def seed_stamped(row: dict) -> dict:
    """``row`` with its SEED_STAMP."""
    out = {k: v for k, v in row.items() if k != SEED_STAMP}
    out[SEED_STAMP] = _seed_content_sha(out)
    return out


def seed_owns(row) -> bool:
    """Whether ``row``, already there under an id or key the seed writes, is the seed's own
    and unchanged since, so a seed may replace or drop it. A stamped row is while its stamp
    is still its content. One seeded before stamps is while it has its ``seeded`` block,
    because no op edits a seeded row in place."""
    if not isinstance(row, dict):
        return False
    stamp = row.get(SEED_STAMP)
    if stamp is None:
        return isinstance(row.get("seeded"), dict)
    return stamp == _seed_content_sha(row)


def name_unused(cfg, name: str) -> Optional[str]:
    """Why ``name`` (or its twin) is still in use in this state, or None. An install writes
    over what it finds, so it starts only when this is None.

    In use: what taken_reason sees, a build of either still in the version store (its
    ``<n>.json`` or ``current:<n>`` alias on a version whose snapshot files are there, other
    than the twin build the reference pin holds), or a reference pin on anything but the
    twin's own build. artifact_delete keeps the rest on purpose: the descriptors and aliases
    of the versions whose files it removed, the versions another alias holds (the twin build
    the kernel's reference pin holds, and the patch and variant builds) and the run rows.
    Those are a deleted kernel's history, which the install sets again (the seed replaces
    a row of its ids only while it is the seed's own, seed_owns), so they do not count.
    Unreadable catalogs count as in use."""
    return taken_reason(cfg, name) or store_use(cfg, name)


def store_use(cfg, name: str) -> Optional[str]:
    """name_unused's version-store part: a build of the kernel or its twin there, or a
    reference pin on anything but the twin's own build. Each alias is read as its kernel's
    heads store it and opened in the very instance it names (versions.resource_path)."""
    from . import versions
    twin = twin_name(name)
    keys = (f"{name}.json", f"current:{name}", f"{twin}.json", f"current:{twin}")
    try:
        pin = versions.alias_version_id(cfg.data_dir, f"ref:{name}")
        held = {k: versions.alias_item_id(cfg.data_dir, k) for k in (f"ref:{name}", *keys)}
        stored = {k: versions.alias_version_id(cfg.data_dir, k) for k in keys}
    except Exception as e:                       # noqa: BLE001 — reported, never guessed
        return f"its version catalog is unreadable ({type(e).__name__})"

    def has_files(alias) -> bool:
        desc = versions.descriptor_of(cfg.data_dir, stored[alias],
                                      kernel=versions.alias_kernel(alias))
        return any(os.path.exists(versions.resource_path(cfg.data_dir, desc, k) or "")
                   for k in ("artifact", "cubin"))
    twin_builds = {held[f"{twin}.json"], held[f"current:{twin}"]} - {None}
    if pin is not None and held[f"ref:{name}"] not in twin_builds:
        # somebody pinned another reference under this name, which an install would leave standing over the tutorial
        return f"the version catalog pins its reference to {versions.content_id(pin) or pin}"
    for key in keys:
        vid = stored[key]
        if vid is not None and (pin is None or held[key] != held[f"ref:{name}"]) \
                and has_files(key):
            return f"the version store holds its build {versions.content_id(vid) or vid}"
    return None


def is_ours_unedited(cfg, d: Path, pending: bool = False) -> bool:
    """Whether what the state holds under a tutorial's name is the tutorial itself,
    unedited (its artifact's ``orig_source`` is the shipped source). With no artifact:
    nothing there, or (``pending``) the work dir an install of ours left. Else the user's."""
    from .versions import artifact_claimed, read_artifact
    if artifact_claimed(cfg.data_dir, d.name):
        try:
            built = read_artifact(cfg.data_dir, d.name).get("orig_source")
            return built == (d / f"{d.name}.cu").read_text(encoding="utf-8")
        except (OSError, ValueError, AttributeError):
            return False
    return pending or not os.path.lexists(os.path.join(cfg.workdir, d.name))


def built_from_shipped(cfg, d: Path) -> bool:
    """The state holds the tutorial built from its own shipped source."""
    from .versions import has_artifact
    return has_artifact(cfg.data_dir, d.name) and is_ours_unedited(cfg, d)


def seeded_files_missing(data_dir: str, name: str, skip_versions=(), current=None) -> List[str]:
    """The files the seeded rows of tutorial ``name`` point at that are gone (default
    persistence keeps the indexes, not the payloads). Rows of ``skip_versions`` don't count,
    nor, once the picked recording's rows are there (``current``), another recording's."""
    want = []
    skip = set(skip_versions or ())
    if current is not None:
        rows = [r for r in stored_runs(data_dir) if isinstance(r.get("seeded"), dict)
                and r["seeded"].get("kernel") == name and r.get("version_id") not in skip]
        if not any(current(r["seeded"]) for r in rows):
            current = None
    for idx, keys in (("rindex", ("runs",)), ("tindex", ("kernels", "tdiffs"))):
        try:
            doc = view_doc(data_dir, idx, f"{idx}_unreadable")
        except TutorialError:
            continue
        for key in keys:
            for row in doc.get(key) or []:
                if not (isinstance(row, dict) and (row.get("seeded") or {}).get("kernel") == name
                        and row.get("version_id") not in skip
                        and (current is None or current(row.get("seeded")))):
                    continue
                want += [row[k] for k in ("file", "ktime_file", "sasstrace_file", "records_file")
                         if isinstance(row.get(k), str)]
                src = row.get("source")
                if row.get("kind") == "profile" and isinstance(row.get("id"), str) \
                        and isinstance(src, dict) and src.get("stored") \
                        and isinstance(src.get("filename"), str):
                    want.append(_page_ref(row["id"], src["filename"]))
    # each through its item's live publication (data_path), never D joined with the row's name
    return sorted({w for w in want if not os.path.exists(data_path(data_dir, w) or "")})


def _page_ref(run_id: str, filename: str) -> str:
    """The reference of a profile run's per-instruction page: a file of the run's page capture
    (captures.py:page_capture_id)."""
    from . import items
    from .captures import page_capture_id
    return items.ref("capture", page_capture_id(run_id), os.path.basename(filename))


def now_recorded_here(data_dir: str, d: Path) -> bool:
    """Was tutorial ``d`` installed with no recording of its arch while one ships now?
    Then an offer seeds it; no upgrade would."""
    from .serve import catalog_ops
    tut = (catalog_ops.load_meta(data_dir).get(d.name) or {}).get("tutorial")
    if not (isinstance(tut, dict) and tut.get("not_recorded")):
        return False
    from .versions import read_artifact
    try:
        arch = read_artifact(data_dir, d.name).get("arch")
    except (OSError, ValueError, AttributeError):
        return False
    return bool(arch) and pick_recording(d, arch) is not None


def _build_vid(data_dir: str, name: str) -> Tuple[Optional[str], Optional[str]]:
    """``(version_id, source_sha256)`` of the state's build of ``name``."""
    from .versions import alias_descriptor
    desc = alias_descriptor(data_dir, f"{name}.json") or {}
    return desc.get('id'), (desc.get('hashes') or {}).get('source_sha256')


def picked_recording(data_dir: str, d: Path):
    """``(pick, is_pick)``: the recording ``d``'s build arch picks now, and a test of a
    ``seeded`` block for being that recording (its ``archive``, else ``recorded_at``). None
    when nothing is picked or it is of another source than the build (its marked earlier
    source aside, ``earlier_source``)."""
    from .versions import read_artifact
    name = d.name
    try:
        arch = read_artifact(data_dir, name).get("arch")
    except (OSError, ValueError, AttributeError):
        return None
    pick = pick_recording(d, arch) if arch else None
    if not pick:
        return None
    _vid, src_sha = _build_vid(data_dir, name)
    try:
        man = read_json(str(d / "recorded" / pick / MANIFEST))
    except (OSError, ValueError, AttributeError):
        return None
    if not src_sha or not isinstance(man, dict):
        return None
    if man.get("source_sha256") != src_sha:
        try:
            if not earlier_source(d, man.get("source_sha256"), src_sha):
                return None
        except TutorialError:
            return None
    arc, rec_at = archive_id(man), man.get("recorded_at")

    def is_pick(sd) -> bool:
        if not (isinstance(sd, dict) and sd.get("arch") == pick):
            return False
        return sd["archive"] == arc if sd.get("archive") else sd.get("recorded_at") == rec_at
    return pick, is_pick


def _seeded_rows(data_dir: str, name: str, vids) -> List[dict]:
    """The seeded run and trace rows of tutorial ``name``'s builds ``vids``."""
    try:
        trows = _tindex(data_dir)["kernels"]
    except TutorialError:
        trows = []
    return [r for r in [*stored_runs(data_dir), *trows]
            if isinstance(r.get("seeded"), dict) and r["seeded"].get("kernel") == name
            and r["seeded"].get("arch") and r.get("version_id") in vids]


def standin_shown(cfg, d: Path):
    """``(shown, pick, is_pick)`` when ``d``'s current build shows another recording than
    this release picks for its arch: a stand-in arch's, or the pick's own older one (then
    ``shown`` is ``pick``). Else None. The offer's repair re-seeds it; only the rows of the
    current build and of the reference its source states count, and it is idempotent."""
    data_dir = cfg.data_dir
    got = picked_recording(data_dir, d)
    if got is None:
        return None
    pick, is_pick = got
    vid, _ = _build_vid(data_dir, d.name)
    rvid = stated_ref_id(data_dir, cfg.workdir, d.name)
    rows = _seeded_rows(data_dir, d.name, (vid, rvid)) if vid else []
    if not rows or any(is_pick(r["seeded"]) for r in rows):
        return None
    archs = sorted({r["seeded"]["arch"] for r in rows})
    return (pick if pick in archs else ", ".join(archs)), pick, is_pick


def ledger_readable(path: str) -> None:
    """Raise when the bench ledger at ``path`` is there but unreadable: its locked writer reads
    such a ledger as empty, and a seed must never write one over it."""
    if not os.path.exists(path):
        return
    try:
        doc = read_json(path)
    except (OSError, ValueError) as e:
        raise TutorialError("ledger_unreadable", f"{path} is unreadable ({e})")
    if not (isinstance(doc, dict) and isinstance(doc.get("entries"), list)):
        raise TutorialError("ledger_unreadable", f"{path} is not a bench ledger")


def _recorded_file_sha(row: dict, rel) -> Optional[str]:
    """The sha256 seeded ``row`` records for its file ``rel`` (an item reference): its
    ``seeded_files`` entry, keyed by that reference, or a trace's ``trace_sha256``."""
    files = row.get("seeded_files")
    return files.get(rel) if isinstance(files, dict) else (
        row.get("trace_sha256") if rel == row.get("file") else None)


def _seeded_file_intact(data_dir: str, row: dict, rel) -> bool:
    """Whether seeded ``row``'s file ``rel`` still has the bytes the row records for it."""
    want = _recorded_file_sha(row, rel)
    p = data_path(data_dir, rel)
    if not want or p is None or os.path.islink(p) or not os.path.isfile(p):
        return False
    try:
        with open(p, "rb") as f:
            return sha256_hex(f.read()) == want
    except OSError:
        return False


def drop_standin_rows(cfg, name: str, keep) -> None:
    """After a re-seed: other recordings' seeded traces and block-trace diffs of the current build
    go (their capture and compare items, so the trace view renders without them), then their
    timing entries. Run rows stay as history. A row somebody changed since it was seeded stays, and
    so does one whose file no longer has the bytes the row records for it; a trace that a staying
    comparison compares stays with it, since a comparison never outlives its inputs. The traces are
    judged and removed in one step under the store's lock, so one published again meanwhile is
    judged as it is then."""
    from . import captures, items
    from .serve.ledger_ops import bench_ledger_path, locked_ledger
    vid, _ = _build_vid(cfg.data_dir, name)
    rvid = stated_ref_id(cfg.data_dir, cfg.workdir, name)

    def stale(r, vids=(vid, rvid)):
        s = r.get("seeded") if isinstance(r, dict) else None
        # a row somebody changed since it was seeded stays
        f = r.get("file") if isinstance(r, dict) else None
        return (isinstance(s, dict) and s.get("kernel") == name
                and not keep(s)
                and r.get("version_id") in vids and seed_owns(r)
                and (f is None or data_path(cfg.data_dir, str(f)) is None
                     or _seeded_file_intact(cfg.data_dir, r, f)))
    with items.held(cfg.data_dir):
        diffs = {(captures.COMPARE, d["id"])
                 for d in captures.of_type(cfg.data_dir, captures.COMPARE, captures.TDIFF)
                 if stale((d.get("meta") or {}).get("row"))}
        compared = {(r.get("kind"), r.get("id"))
                    for d in items.list_items(cfg.data_dir, captures.COMPARE)
                    if (captures.COMPARE, d["id"]) not in diffs
                    for r in (d.get("meta") or {}).get("refs") or [] if isinstance(r, dict)}
        doomed = sorted(diffs) + [
            (captures.CAPTURE, d["id"])
            for d in captures.of_type(cfg.data_dir, captures.CAPTURE, captures.TRACE)
            if stale((d.get("meta") or {}).get("row")) and (captures.CAPTURE, d["id"]) not in compared]
        if doomed:
            captures.remove_with_comparisons(cfg.data_dir, doomed)
    for art, v in ((name, vid), (twin_name(name), rvid)):
        lpath = bench_ledger_path(cfg.workdir, art)
        if v and os.path.exists(lpath):
            with locked_ledger(lpath) as led:
                ledger_readable(lpath)
                led["entries"] = [e for e in led["entries"] if not stale(e, (v,))]


# interrupted offers of one tutorial set after which a start stops trying it (`again` asks)
MAX_ATTEMPTS = 3


# every shipped version of each tutorial's source, plans and build record (sha256),
# generated by scripts/tutorial_shipped.py
SHIPPED_FILE = "shipped_sources.json"
SHIPPED_SCHEMA = "tutorial-shipped@1"
# what an upgrade replaced, as a tutorial directory plus prior.json
PRIOR_DIR = "tutorials_prior"
PRIOR_SCHEMA = "tutorial-prior@1"


def sha256_text(data) -> str:
    """sha256 of a source or plan as a build posts it: bytes as UTF-8 text with universal
    newlines; a string as it is."""
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return sha256_hex(data.encode("utf-8"))


def build_key(build) -> str:
    """A build record as one key: ``none`` for none."""
    rec = {k: v for k, v in build.items() if v is not None} if isinstance(build, dict) else {}
    if not rec:
        return "none"
    return sha256_hex(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def restore_hint(name: str) -> str:
    return (f'tutorial_offer {{"restore": "{name}", "dry_run": true}} to see what it would do, '
            f'then tutorial_offer {{"restore": "{name}"}} (POST /api/tutorial_offer; on the serve '
            f"host: python -m lineinfo_split.tutorial restore --data DATA --work WORK --kernel {name} "
            "[--dry-run])")


def artifact_source(data_dir: str, name: str):
    """(the artifact's orig_source, its files list) or raises OSError/ValueError."""
    from .versions import read_artifact
    art = read_artifact(data_dir, name)
    if not isinstance(art, dict):
        raise ValueError("not an object")
    return art.get("orig_source"), art.get("files"), art


def upgrade_check(cfg, d: Path, rec: dict, known, pending) -> Optional[Tuple[Optional[dict], Optional[str]]]:
    """Whether tutorial ``d`` is an upgrade: None when it is no candidate (not installed by
    an offer, deleted, or shipped already); else ``(info, None)`` to replace it or ``(None,
    why)`` to leave it. Replaced only when unedited (source, plans and build record shipped,
    no SASS edit of its own, its twin that source's, not put back by the user) and only when
    every build the rebuild moves off is in the version store."""
    from . import versions
    name, twin = d.name, twin_name(d.name)
    if name not in set(rec.get("installed") or []) or not versions.artifact_claimed(cfg.data_dir, name):
        return None
    try:
        src, files, art = artifact_source(cfg.data_dir, name)
    except (OSError, ValueError) as e:
        return None, f"its artifact is unreadable ({e})"
    new_src = (d / f"{name}.cu").read_text(encoding="utf-8")
    if src == new_src or not isinstance(src, str):
        return None                     # the shipped one already, or no tutorial at all
    old = sha256_hex(src.encode("utf-8"))
    if isinstance(known, str):
        return None, f"its source {old[:12]} is not the shipped one, and {known}"
    k = known.get(name) or {}
    hist = [e for e in (rec.get("upgraded") or {}).get(name) or [] if isinstance(e, dict)]
    if name not in pending and any(e.get("from") == old and upgrade_finished(cfg, d, e, i == len(hist) - 1)
                                   for i, e in enumerate(hist)):
        return None, (f"it is at {old[:12]}, the version an earlier offer replaced: "
                      "put back by the user")
    if old not in (k.get("source") or []):
        return None, (f"its source {old[:12]} is no shipped version (edited, or one this "
                      "release does not list)")
    why = user_edits(cfg, name, files, k, [src])
    if why:
        return None, why
    pj = _patches(cfg.workdir, name)
    prior_build = launch_build(cfg.workdir, name)
    try:
        ident = build_identity(cfg.data_dir, cfg.workdir, name)
    except TutorialError as e:
        return None, f"its build is not in the version store ({e})"
    # each build the rebuild moves off, as the kernel holding it (an alias exactly as stored): the kernel's, the
    # reference its source states (build_identity, None when it went with the twin's delete) and the twin's head
    moved = [(ident["version_id"], name), (ident["ref_version_id"], twin),
             (versions.alias_version_id(cfg.data_dir, f"{twin}.json"), twin)]
    moved += [(r.get("version_id"), name) for r in pj["patches"].values() if isinstance(r, dict)]
    for vid, kernel in dict.fromkeys((v, k) for v, k in moved if v):
        desc = versions.descriptor_of(cfg.data_dir, vid, kernel=kernel)
        keys = ["artifact"] + (["cubin"] if ((desc or {}).get("hashes") or {}).get("cubin_sha256")
                               else [])
        if not desc or not all(os.path.isfile(versions.resource_path(cfg.data_dir, desc, k) or "")
                               for k in keys):
            return None, (f"its runs and captures belong to build {versions.content_id(vid) or vid}, "
                          "which the version store does not hold: a rebuild would lose it")
    return {"from": old, "to": sha256_hex(new_src.encode("utf-8")),
            "to_twin": twin_source_sha(new_src, name),
            "prior_version_id": ident["version_id"],
            "prior_ref_version_id": ident["ref_version_id"],
            "arch": art.get("arch") or ident["arch"],
            **({"build": {k2: v for k2, v in prior_build.items() if v is not None}}
               if build_key(prior_build) != "none" else {})}, None


def upgrade_finished(cfg, d: Path, entry: dict, last: bool = True) -> bool:
    """Whether the ``upgraded`` entry ``entry`` of tutorial ``d`` finished, or `restore` undid
    it, so that its ``from`` source showing again is the user's doing. The marks decide:
    `restore`'s ``restoring`` or ``restored_at`` and the offer's ``done_at`` say yes, the
    offer's ``failed`` says no. An entry from before those marks finished, unless
    it is the name's ``last`` and :func:`never_finished` shows that it did not."""
    if entry.get("restored_at") or entry.get("restoring"):
        return True
    if entry.get("failed"):
        return False
    return bool(entry.get("done_at")) or not (last and never_finished(cfg, d, entry))


def never_finished(cfg, d: Path, entry: dict) -> bool:
    """Whether an unmarked ``upgraded`` entry (written before ``done_at`` existed)
    is an upgrade that failed and was never finished. A finished upgrade seeds the recording
    of its ``to`` source, so it is one when the artifact is at ``from`` again, the tutorial
    ships a recording for the entry's arch, and the state holds no seeded capture of any
    build of ``to`` (none, or only the failed bake's). ``to`` need not be the source shipped
    now: a later release may have changed it again. Anything it cannot read or tell counts
    as finished, which leaves the tutorial as it is."""
    name = d.name
    if any(entry.get(k) for k in ("done_at", "failed", "restoring", "restored_at")):
        return False
    to, arch = entry.get("to"), entry.get("arch")
    if not (isinstance(to, str) and isinstance(arch, str)) or \
            artifact_source_sha(cfg.data_dir, name) != entry.get("from"):
        return False
    for a in dict.fromkeys((arch, getattr(cfg, "arch", None) or arch)):
        # the build's arch and the offer's: a finished upgrade that seeded nothing on either
        # leaves no capture to look for
        if not_recorded_here(d, a) or pick_recording(d, a) is None:
            return False
    current, by_id = _catalog_index(cfg.data_dir, name)
    if not by_id.get(current):
        return False                    # the catalog does not show the current build: unreadable
    def field(v, part, key):
        got = v.get(part) if isinstance(v, dict) else None
        return got.get(key) if isinstance(got, dict) else None
    vids = {vid for vid, v in by_id.items()
            if field(v, "hashes", "source_sha256") == to
            and field(v, "target", "kernel") in (name, twin_name(name))}
    if not vids:
        return True                     # the failed bake never even recompiled
    try:
        rows = list(stored_runs(cfg.data_dir))
        rows += _tindex(cfg.data_dir)["kernels"]
        for art in (name, twin_name(name)):
            rows += list(bench_ledger_entries(cfg.workdir, art))
    except Exception:                    # noqa: BLE001 — unreadable: no telling
        return False
    return not any(isinstance(r, dict) and isinstance(r.get("seeded"), dict)
                   and r["seeded"].get("kernel") == name and r.get("version_id") in vids
                   for r in rows)


def retry_tries(info, digest: str) -> int:
    """How many offers of tutorial set ``digest`` tried a failed upgrade again (its
    ``retry_upgrade`` record ``info``); another set's count as none."""
    try:
        return int(info.get("tries") or 0) if info.get("set") == digest else 0
    except (AttributeError, TypeError, ValueError):
        return 0


def launch_doc(workdir: str, name: str) -> dict:
    """``work/<name>/launch_spec.json`` as it stands ({} for none); ValueError when unreadable."""
    try:
        spec = read_json(os.path.join(workdir, name, "launch_spec.json"))
    except FileNotFoundError:
        return {}
    except OSError as e:
        raise ValueError(str(e))
    return spec if isinstance(spec, dict) else {}


def launch_build(workdir: str, name: str):
    """The build record of ``work/<name>/launch_spec.json`` (None for none); ValueError when
    unreadable."""
    return launch_doc(workdir, name).get("build")


def set_build_record(cfg, name: str, build) -> None:
    """Make ``work/<name>/launch_spec.json``'s build record exactly ``build``; the
    launch_spec op only merges, so it cannot put back a record with fewer fields."""
    from .serve.launch_spec import locked_record
    if build_key(launch_build(cfg.workdir, name)) == build_key(build):
        return
    with locked_record(cfg.workdir, name, cfg) as (rec, ctl):
        rec["build"] = {k: v for k, v in (build or {}).items() if v is not None}


def _work_source_edited(cfg, n: str) -> Optional[str]:
    """Why kernel ``n``'s source in work/ is not what its last build left (a hand edit that a
    rebuild would overwrite), or None. The source is <n>.cu.orig where the inline-SASS
    pre-pass keeps one (<n>.cu is then its rewrite), else <n>.cu, and it must be the
    artifact's orig_source. Each file the build's tree record names must still have its
    recorded bytes, which covers the rewrite too."""
    from .serve import tree_record
    from .versions import has_artifact
    wdir = Path(cfg.workdir, n)
    src = wdir / f"{n}.cu.orig"
    if not src.exists():
        src = wdir / f"{n}.cu"
    if not has_artifact(cfg.data_dir, n):
        # a source no artifact was built from (a build cut off before it, then perhaps edited)
        return f"its work source {n}/{src.name} has no artifact (edited)" if src.exists() else None
    try:
        built = artifact_source(cfg.data_dir, n)[0]
        staged = src.read_bytes() if src.exists() else None
    except (OSError, ValueError) as e:
        return f"{n}'s source is unreadable ({e})"
    if staged is not None and isinstance(built, str) and staged != built.encode("utf-8"):
        return f"its work source {n}/{src.name} is edited"
    if os.path.exists(os.path.join(wdir, tree_record.FILE)):
        doc = tree_record.read(cfg.workdir, n)
        if doc is None:
            return f"{n}'s build record {tree_record.FILE} is unreadable"
        if "source" not in doc:
            return f"{n} was built from a source tree (edited)"
        for rel, want in sorted(doc["files"].items()):
            p = wdir / rel
            try:
                have = sha256_hex(p.read_bytes()) if p.is_file() else None
            except OSError as e:
                return f"{n}/{rel} is unreadable ({e})"
            if have != want:
                return f"its work source {n}/{rel} is edited"
    return None


def user_edits(cfg, name: str, files, k: dict, sources, twin_shas=()) -> Optional[str]:
    """Why what the state holds under tutorial ``name`` is the user's beyond its source,
    else None: a multi-file build, an unshipped plan or build record, a SASS edit other
    than the build's inline SASS, or a twin of none of ``sources``. A patch a tool recorded
    for its own measurement (a Warp timeline's ktime shards) is no edit, and neither is an
    inline-sass patch of the kernel or its twin: it applies the blocks of the source checked
    here, perhaps with options a person picked (mode, force), and the next build replaces it.
    Every build of the twin (an install's REF_STEP, a compare that asks for this source's
    reference) patches it again, so a twin whose source keeps __sass__ blocks gains such a patch
    each time. Every build of the twin also writes the twin's build record from the
    kernel's, and beside it what it wrote (launch_spec.TWIN_BUILD_KEY), so that record is no
    edit either while it is unchanged. A twin built for an earlier build of the kernel (a reset
    after an edited build asked for its reference) is replaced by the next build of the twin, so
    its source is no edit."""
    from .patch_stack import TOOL_PATCH_KINDS
    from .serve.launch_spec import TWIN_BUILD_KEY
    not_edits = TOOL_PATCH_KINDS | {"inline-sass"}
    twin = twin_name(name)
    if files and not (len(files) == 1 and isinstance(files[0], dict)
                      and files[0].get("path") == f"{name}.cu"):
        return "it is a multi-file build (edited)"
    for n in (name, twin):
        why = _work_source_edited(cfg, n)
        if why:
            return why
    # the kernel's plans alone: its twin launches with them (serve/plan_names.py:plan_owner), and plans an
    # older twin build copied beside it are read by nothing, so they edit nothing
    pdir = Path(cfg.workdir, name, "plans")
    for p in sorted(pdir.glob("*.py")):
        # a Python plan is the user's: none ships
        return f"its launch plan {name}/{p.name} is the user's"
    for p in sorted(pdir.glob("*.toml")):
        if sha256_text(p.read_bytes()) not in (k.get("plans") or {}).get(p.stem, []):
            return f"its launch plan {name}/{p.stem} is edited"
    for n in (name, twin):
        if n == twin and not os.path.isdir(os.path.join(cfg.workdir, n)):
            continue                             # no twin here: nothing a rebuild overwrites
        try:
            spec = launch_doc(cfg.workdir, n)
        except ValueError as e:
            return f"{n}'s launch_spec.json is unreadable ({e})"
        build = spec.get("build")
        if build_key(build) in (k.get("build") or []):
            continue
        # the record the twin's last build wrote, which a person has not changed since
        if n == twin and TWIN_BUILD_KEY in spec and build_key(build) == build_key(spec[TWIN_BUILD_KEY]):
            continue
        return "its build settings are edited" if n == name else "its reference's build settings are edited"
    for n in (name, twin):
        try:
            pj = _patches(cfg.workdir, n)
        except TutorialError as e:
            return str(e)
        own = [f"p{pid} ({r.get('kind') if isinstance(r, dict) else '?'})"
               for pid, r in sorted(pj["patches"].items())
               if not (isinstance(r, dict) and r.get("kind") in not_edits)]
        if own:
            return f"{n} has SASS edits ({', '.join(own)})"
    from .versions import has_artifact
    # only the twin built for the kernel's current build: an older one is replaced by the next build of the twin
    if has_artifact(cfg.data_dir, twin) and stated_ref_id(cfg.data_dir, cfg.workdir, name) is not None:
        tsha = artifact_source_sha(cfg.data_dir, twin)
        if tsha is None or tsha not in set(twin_shas).union(*(own_twin_shas(s, name) for s in sources)):
            return f"its reference twin {twin} is edited"
    return None


def prior_source_path(data_dir: str, name: str, entry: dict) -> Path:
    """The saved prior source of ``entry``, or the no_prior refusal."""
    src_p = Path(data_dir, entry["prior"], name, f"{name}.cu")
    if not src_p.is_file() or sha256_text(src_p.read_bytes()) != entry["from"]:
        raise TutorialError("no_prior", f"{name}: the saved prior source "
                            f"({entry['prior']}/{name}/{name}.cu) is missing or changed")
    return src_p


def catalog_unreadable(data_dir: str) -> Optional[str]:
    """Why a catalog an offer writes into cannot be read, or None: of the kernel, run and trace
    catalogs, those whose renderer has not landed (a rendered view is rendered again from the
    items, so its file is never read or written)."""
    for p in (Path(view_path(data_dir, n)) for n in ("index", "rindex", "tindex") if not rendered(n)):
        if not p.exists():
            continue
        label = f"data/{p.relative_to(data_dir).as_posix()}" if p.is_relative_to(data_dir) else str(p)
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return f"{label} is unreadable ({e})"
        if not isinstance(doc, dict):
            return f"{label} is not a catalog"
    return None


def read_config(data_dir: str, workdir: str, arch: str):
    """``offline_config`` without its makedirs: a dry run creates nothing."""
    from .launch.context import PlanContext
    return PlanContext(workdir=workdir, data_dir=data_dir, arch=arch, gpu_type=None,
                       sources={}, cubins={}, actor=SEED_ACTOR, compile_only=arch)


def redo_blocked(cfg, d: Path, known, last: dict) -> Optional[str]:
    """Why a cut-off upgrade of ``d`` is not finished: edited since, or no shipped list."""
    if isinstance(known, str):
        return f"an upgrade was cut off, and {known}"
    try:
        files = artifact_source(cfg.data_dir, d.name)[1]
        prior = Path(cfg.data_dir, str(last.get("prior")), d.name, f"{d.name}.cu")
        sources = [(d / f"{d.name}.cu").read_text(encoding="utf-8")] + \
            ([prior.read_text(encoding="utf-8")] if prior.is_file() else [])
    except (OSError, ValueError) as e:
        return f"an upgrade was cut off, and its state is unreadable ({e})"
    why = user_edits(cfg, d.name, files, known.get(d.name) or {}, sources)
    return f"an upgrade was cut off, and since then {why}" if why else None


def artifact_source_sha(data_dir: str, name: str) -> Optional[str]:
    """sha256 of the source the artifact ``name`` was built from, or None."""
    try:
        src = artifact_source(data_dir, name)[0]
    except (OSError, ValueError):
        return None
    return sha256_hex(src.encode("utf-8")) if isinstance(src, str) else None



#: SHIPPED_FILE's ``kernels`` per tutorial directory, with the file's full stat
_SHIPPED_CACHE: Dict[str, tuple] = {}


def _shipped_kernels(tutorial_dir=None) -> Optional[dict]:
    """SHIPPED_FILE's ``kernels``, read again only when the file changes; None when it is
    missing or unreadable."""
    from .statkey import from_stat
    p = str(Path(tutorial_dir or TUTORIAL_DIR) / SHIPPED_FILE)
    try:
        sig = from_stat(os.stat(p))
        got = _SHIPPED_CACHE.get(p)
        if got is None or got[0] != sig:
            doc = json.loads(Path(p).read_text(encoding="utf-8"))
            kernels = doc.get("kernels") if isinstance(doc, dict) \
                and doc.get("schema") == SHIPPED_SCHEMA else None
            got = (sig, kernels if isinstance(kernels, dict) else None)
            if from_stat(os.stat(p)) == sig:
                _SHIPPED_CACHE[p] = got
        return got[1]
    except (OSError, ValueError):
        return None


def _lesson(name, tutorial_dir=None):
    """``(lesson, its shipped versions)`` when ``name`` is a lesson's kernel or its ``__ref``
    twin, else None."""
    if not isinstance(name, str) or not name:
        return None
    lesson = kernel_of(name)
    k = (_shipped_kernels(tutorial_dir) or {}).get(lesson)
    return (lesson, k) if isinstance(k, dict) else None


def shipped_plan_stems(name, tutorial_dir=None) -> List[str]:
    """The plan stems lesson ``name`` (or its twin) ships; [] for any other kernel."""
    got = _lesson(name, tutorial_dir)
    plans = got[1].get("plans") if got else None
    return sorted(plans) if isinstance(plans, dict) else []


def plan_note(cfg, name, plan_path, source=None, tutorial_dir=None) -> Optional[str]:
    """A warning that lesson kernel ``name`` (or its ``__ref`` twin) runs under a plan sized
    for another source, or None: an offer installed the lesson, ``plan_path`` is byte for
    byte a plan the lesson ships, and the source (``source``, else the lesson artifact's) is
    no shipped version. The shipped list pairs no plan with a source, so this cannot tell
    whether the edit changed a size. Anything it cannot read gives None."""
    got = _lesson(name, tutorial_dir)
    if got is None or not isinstance(plan_path, str) or not plan_path.endswith(".toml"):
        return None
    lesson, k = got
    stem = os.path.basename(plan_path)[:-len(".toml")]
    plans = k.get("plans")
    shas = plans.get(stem) if isinstance(plans, dict) else None
    sources = k.get("source")
    if not (isinstance(shas, list) and isinstance(sources, list)):
        return None
    try:
        if sha256_text(Path(plan_path).read_bytes()) not in shas:
            return None
        installed = (read_offered(cfg.data_dir) or {}).get("installed")
        if not (isinstance(installed, list) and lesson in installed):
            return None
        if not isinstance(source, str):
            source = artifact_source(cfg.data_dir, lesson)[0]
    except (OSError, ValueError, TutorialError):
        return None
    # line endings as the shipped list hashes them
    if not isinstance(source, str) or sha256_text(source.encode("utf-8")) in sources:
        return None
    return (f"The launch plan {name}/{stem}.toml is shipped with the {lesson} lesson, and the "
            "source is edited, so check the grid, block and buffer sizes against your edit "
            "(any change to the plan ends this note).")
