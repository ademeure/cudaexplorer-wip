"""Tutorial kernels and their recorded captures: the ``tutorial@1`` bundle.

docs/TUTORIAL_BUNDLES.md is the contract, and docs/TUTORIAL_KERNELS.md says how a
sources-only tutorial is written.  Three entries:

* ``record``: read a RECORDING (a serve's data dir and workdir after the
  captures ran on a real GPU) and write ``<kernel>/recorded/<arch>/``:
  ``manifest.json`` plus ONE ``captures.tar.xz`` holding every payload.
  Nothing is hand-written: stored files are copied byte for byte, catalog
  rows are copied as recorded minus the host-local fields (the actor, an
  absolute path).  The tar is deterministic (sorted members, fixed mtime,
  uid and mode; single-threaded xz), so the same state gives the same bytes.
* ``seed``: load one bundle into a data dir whose kernel is ALREADY BUILT on
  this host (recompile, inline_sass, inline_sass_ref, plan).  Every record is
  mapped onto this host's ids (version, patch, artifact sha, run and trace
  ids); the ids it mints are derived from the bundle, so seeding twice
  replaces the same rows.  Every seeded row and document carries
  ``seeded: {bundle, kernel, arch, gpu, recorded_at, build_match, host_arch,
  archive}`` (archive: which bundle, :func:`archive_id`).
* ``bake``: build every tutorial kernel in process (the serve's own op
  functions, compile only: no GPU, no network) into a fresh data dir and
  workdir, then seed.  For image build time: first start only copies it.

``offer`` does the same for a state that already exists: it installs what
the state was never offered and replaces an unedited older shipped version
it installed (the prior version stays readable; ``restore`` puts it back).

``--sources-only`` (``bake`` and ``offer``) builds and tags every tutorial and
seeds no recording: no run, ktime, trace or profile row enters the store. The
offered record then carries ``sources_only: true``, and every later offer of
that store keeps to it, with or without the option. ``offered`` prints that
record, so a caller outside the package reads it through the store's own reader.
That reader may write: in a store carried from the old layout, the first read
turns the carried tutorials_offered.json into the store's head.

CLI: ``python -m lineinfo_split.tutorial {record,seed,bake,offer,restore,offered} --help``."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .names import twin_name
from .stamps import stamp_key
from .tutorial_bundle import (ARCHIVE, DEFAULT_KERNEL, ENDPOINT_ID_RE, FALLBACK_OPS, KINDS, MANIFEST,
    MAX_ATTEMPTS, PRIOR_DIR, PRIOR_SCHEMA, SCHEMA, SEED_ACTOR, SHIPPED_FILE, SHIPPED_SCHEMA, TUTORIAL_DIR,
    TUTORIAL_HEADER_RE, URL_RE, UUID_RE, arch_number, archive_id, artifact_source,
    artifact_source_sha, below_floor, board_groups, board_problems, build_identity,
    built_from_shipped, capture_boards, capture_label, catalog_unreadable, check_part, choose_arch,
    data_path,
    derived_id, drop_standin_rows, is_ours_unedited, is_recorded, json_bytes, kernel_build,
    kernel_functions, load_bundle, min_sm, not_recorded_here, now_recorded_here, now_utc,
    offline_config, own_recording_only, parse_require, pick_captures, pick_recording,
    picked_recording, prior_source_path, put_data_file, read_config, read_json,
    never_finished, read_offered, recorded_arches, redact_urls, MODAL_ID_RE, redo_blocked, remap_ids,
    required_kinds, restore_hint, retry_tries, scrub_row, seeded_files_missing,
    set_build_record, set_measured_here, sha256_hex, sha256_text, standin_recordings, standin_shown, name_unused, seed_owns, seed_stamped, store_use, taken_reason, tar_xz, ledger_readable, take_aside, remove_if, create_new, toolkit_versions,
    trace_dump, TutorialError, twin_ops, has_twin, REF_STEP, ref_step_error, twin_source_sha, earlier_source, toolkit_mark, settle_unverified, upgrade_check,
    check_recorded_toolkit, recorded_toolchain, seeded_captures, twin_versions,
    user_edits, write_atomic,
    write_offered)


def default_tutorial_dir() -> Path:
    return TUTORIAL_DIR


def _root(tutorial_dir) -> Path:
    return Path(tutorial_dir) if tutorial_dir else default_tutorial_dir()


def record(data_dir: str, workdir: str, kernel_dir, *,
           functions: Optional[List[str]] = None, arch: Optional[str] = None,
           require=None, out_root=None, toolkit: Optional[dict] = None,
           board: Optional[str] = None, board_source: Optional[str] = None,
           name: Optional[str] = None) -> dict:
    """Write ``<kernel_dir>/recorded/<arch>/`` from a recording -> the manifest.
    ``data_dir``/``workdir`` are the recording serve's (read only). Every kind found for a
    function of the current build ships; ``require`` names the kinds that must be there,
    and a missing one, or a function with no capture at all, refuses with nothing
    written. ``name`` is the kernel's name in the recording serve when it is not its directory's
    (a starting kernel, starting_kernels.py), and :func:`seed` then takes the same name."""
    kernel_dir = Path(kernel_dir)
    name = name or kernel_dir.name
    source, plans, functions = _record_inputs(kernel_dir, functions)
    ident = build_identity(data_dir, workdir, name)
    if ident["source_sha256"] != sha256_hex(source):
        raise TutorialError(
            "recording_stale",
            f"the recording's current build of {name} is of another source "
            f"({str(ident['source_sha256'])[:12]}) than {kernel_dir / f'{kernel_dir.name}.cu'} "
            f"({sha256_hex(source)[:12]})",
            hint="rebuild and re-record from the tracked source")
    rec_arch = ident["arch"]
    if arch is not None and arch != rec_arch:
        raise TutorialError("arch_mismatch",
                            f"the recording is built for {rec_arch}, not {arch}")
    check_part(rec_arch or "")
    # the manifest names the toolkit that built the recording, never only this host's
    host_toolkit = toolkit if toolkit is not None else toolkit_versions()
    check_recorded_toolkit(name, recorded_toolchain(data_dir, name), host_toolkit)
    required = required_kinds(require, functions)
    pack = _Recording(data_dir, name, rec_arch)
    twins_checked: set = set()
    for fn in functions:
        got = pick_captures(data_dir, workdir, ident, fn)
        # the reference builds' captures ship too (the twin's, or a version a compare run named),
        # so each one they name must be of the same toolkit
        for tvid in twin_versions(got, name, ident.get("ref_version_id")) - twins_checked:
            if not tvid:
                # never fall through to the kernel's own build (recorded_toolchain's default)
                raise TutorialError(
                    "toolkit_unknown", f"{name}'s reference twin {twin_name(name)}: its side of a "
                    f"compare run of {fn} ships, and no reference is built for the current build, so nothing "
                    "says which toolkit built it",
                    hint="install the tutorial again here, which builds the kernel and its reference, then capture "
                         "again and record")
            ref = f"{name}'s reference {tvid}" + (f" (its twin {twin_name(name)})"
                                                 if tvid == ident.get("ref_version_id") else "")
            check_recorded_toolkit(ref, recorded_toolchain(data_dir, name, version_id=tvid),
                                   host_toolkit, rebuild_hint="build the kernel again on this host and then its "
                                   "reference (an install of the tutorial builds both) with this toolkit, then "
                                   "capture again and record")
            twins_checked.add(tvid)
        # a seed writes its rows under the build's own name for the function (_functions_here): a kind that only a
        # seeded row of that name holds would otherwise be left out of the recording without a word
        there = pick_captures(data_dir, workdir, ident, _functions_here(data_dir, name, [fn])[fn])
        seeded = seeded_captures(got) + [k for k in seeded_captures(there) if k not in got]
        if seeded:
            # a row seeded from a shipped recording is that recording's, so it never re-records
            # (or settles the unverified mark of) anything
            raise TutorialError(
                "seeded_capture",
                f"{name}/{fn}: the newest {', '.join(seeded)} capture of the current build was "
                "seeded from a shipped recording, not captured on this recording's GPU",
                hint="run it on the GPU, then generate again")
        missing = [k for k in required[fn] if k not in got]
        if missing or not got:
            raise TutorialError(
                "capture_missing",
                f"{name}/{fn}: no {', '.join(missing) or 'stored'} capture of the current build "
                f"(version {ident['version_id']}, patch p{ident['patch_id']})",
                hint="record it on the GPU, then generate again")
        pack.add_function(fn, got)
    pack.check_one_board(board, board_source)
    pack.check_no_host_data([os.path.realpath(data_dir), os.path.realpath(workdir),
                             os.path.expanduser("~")])
    archive = tar_xz(pack.members)
    gpu = pack.gpu
    manifest = {
        "schema": SCHEMA, "kernel": name, "functions": functions, "arch": rec_arch,
        "gpu": {"gpu_type": gpu.get("gpu_type_requested") or gpu.get("gpu_type"),
                "device_name": gpu.get("device_name"),
                **({"board": board, "board_source": board_source} if board else {})},
        "recorded_at": pack.newest[:10] or None,
        "toolkit": host_toolkit,
        "source_sha256": sha256_hex(source),
        "plan_sha256": {fn: plans[fn] for fn in functions},
        "build": {**{k: ident[k] for k in ("cubin_sha256", "function_sass_sha256",
                                           "base_cubin_sha256", "patch_kind")},
                  "recorded_ids": {k: ident[k] for k in (
                      "version_id", "patch_id", "artifact_sha256", "ref_version_id",
                      "ref_artifact_sha256")}},
        "archive": {"file": ARCHIVE, "sha256": sha256_hex(archive), "bytes": len(archive)},
        "captures": pack.captures,
    }
    out = Path(out_root) if out_root else kernel_dir / "recorded" / rec_arch
    write_atomic(out / ARCHIVE, archive)
    write_atomic(out / MANIFEST, redact_urls(json_bytes(manifest), pack.board_ids)[0])
    if out_root is None:
        # the re-record drops what it made current from recorded/unverified.json (Seeding rule 7)
        settle_unverified(kernel_dir)
    return manifest


def _record_inputs(kernel_dir: Path, functions: Optional[List[str]]):
    """-> (source bytes, plan sha per function, the functions to record): every function
    named needs its ``<function>.toml`` launch plan."""
    src_path = kernel_dir / f"{kernel_dir.name}.cu"
    try:
        source = src_path.read_bytes()
    except OSError as e:
        raise TutorialError("no_source", f"{src_path}: {e}")
    plans = {p.stem: sha256_hex(p.read_bytes()) for p in sorted(kernel_dir.glob("*.toml"))}
    functions = list(functions) if functions else sorted(plans)
    if not functions:
        raise TutorialError("no_plan", f"{kernel_dir} has no <function>.toml launch plan")
    for fn in functions:
        check_part(fn)
        if fn not in plans:
            raise TutorialError("no_plan", f"function {fn!r} has no plan "
                                f"{kernel_dir / (fn + '.toml')}")
    return source, plans, functions


class _Recording:
    """The bundle being packed: archive members, one manifest entry per capture, the GPU the
    runs name, the newest capture time, and the boards' UUID groups (redacted wherever they
    appear, board_groups)."""

    def __init__(self, data_dir: str, name: str, rec_arch: str):
        self.data_dir = data_dir
        self.name = name
        self.rec_arch = rec_arch
        self.members: List[Tuple[str, bytes]] = []
        self.board_ids: set = set()
        self.captures: List[dict] = []
        self.gpu: dict = {}
        self.newest = ""

    def _read(self, rel: str) -> bytes:
        # a row names an item's file by reference: it opens in the item's live publication
        path = data_path(self.data_dir, rel)
        if path is None:
            raise FileNotFoundError(f"{rel} is not in {self.data_dir} (its item is gone)")
        with open(path, "rb") as f:
            return f.read()

    def add_function(self, fn: str, got: Dict[str, dict]) -> None:
        """Pack every capture of one function (``got``: kind -> picked capture)."""
        kinds = [k for k in KINDS if k in got]
        run_gpu = next((r["gpu"] for k in kinds
                        for r in ([got[k]["row"]["a"]] if k == "btrace" else [got[k]["row"]])
                        if isinstance(r.get("gpu"), dict) and r["gpu"].get("device_name")),
                       None)
        if run_gpu and not self.gpu:
            self.gpu = run_gpu
        for kind in kinds:     # every board this recording names, before anything is redacted
            for r in ([got[kind]["row"]] + [data for _, data in got[kind].get("blobs") or []]):
                self.board_ids |= board_groups(r if isinstance(r, bytes) else json_bytes(r))
            for _, rel in got[kind]["files"]:
                self.board_ids |= board_groups(self._read(rel))
        for kind in kinds:
            self._add_capture(fn, kind, got[kind], run_gpu or {})

    def _add_capture(self, fn: str, kind: str, c: dict, run_gpu: dict) -> None:
        row = c["row"]
        rows = [row["a"], row["b"], row["tdiff"]] if kind == "btrace" else [row]
        for r in rows:
            g = r.get("gpu") if isinstance(r.get("gpu"), dict) else {}
            if g.get("sm_arch") and g["sm_arch"] != self.rec_arch:
                raise TutorialError(
                    "arch_mismatch", f"{self.name}/{fn} {kind}: recorded on "
                    f"{g['sm_arch']}, the build is {self.rec_arch}")
            at = str(r.get("created_at") or "")
            if stamp_key(at) > stamp_key(self.newest):
                self.newest = at
        shipped = ({k: scrub_row(v) for k, v in row.items()} if kind == "btrace"
                   else scrub_row(row))
        body, n_urls = redact_urls(json_bytes(shipped), self.board_ids)
        base = f"{fn}/{kind}"
        entry = {"kind": kind, "function": fn, "member": f"{base}/row.json",
                 "sha256": sha256_hex(body), "bytes": len(body), "payloads": []}
        if n_urls:
            entry["redacted_urls"] = n_urls
        self.members.append((entry["member"], body))
        for role, rel in c["files"]:
            data = self._read(rel)
            # the records file (zlib-compressed rings) is not JSON
            data, n_urls = (data, 0) if role == "records" else redact_urls(data, self.board_ids)
            ext = next((x for x in (".trace.json", ".btdiff.json", ".source.json")
                        if rel.endswith(x)), os.path.splitext(rel)[1] or ".bin")
            self._add_payload(entry, f"{base}/{check_part(role)}{ext}", role, data, n_urls)
        for role, data in c.get("blobs") or []:
            # a row that is not a file of its own (the twin's ledger entry)
            self._add_payload(entry, f"{base}/{check_part(role)}.json", role,
                              *redact_urls(data, self.board_ids))
        label, extra = capture_label(kind, row, run_gpu)
        entry["label"] = label
        entry.update({k: v for k, v in extra.items() if v is not None})
        self.captures.append(entry)

    def _add_payload(self, entry: dict, member: str, role: str, data: bytes, n_urls: int):
        self.members.append((member, data))
        entry["payloads"].append({"role": role, "member": member, "sha256": sha256_hex(data),
                                  "bytes": len(data),
                                  **({"redacted_urls": n_urls} if n_urls else {})})

    def check_one_board(self, board: Optional[str], board_source: Optional[str]) -> None:
        """Every capture from one board, the one its label names: a mixed recording is
        refused."""
        seen = []
        for m, data in self.members:
            if m.endswith(".json"):
                with contextlib.suppress(ValueError):
                    seen += capture_boards(json.loads(data), m)
        label = dict(self.gpu) if isinstance(self.gpu, dict) else {}
        if board:
            label.update(board=board, board_source=board_source or "")
        probs = board_problems(seen, label)
        if probs:
            raise TutorialError("board_mismatch", f"{self.name}: " + "; ".join(probs),
                                hint="record it again on the board the GPU type names "
                                     "(a run's gpu.device_name says which board ran)")

    def check_no_host_data(self, roots: List[str]) -> None:
        """No member names a live URL, a KernelBox endpoint's digest (an ``endpoint_id`` field, or
        the words a saved error names it by), a GPU UUID or a path of the recording host."""
        for m, data in self.members:
            if URL_RE.search(data):
                raise TutorialError("host_url", f"{m} still names a URL",
                                    hint="live URLs stay out of a tutorial bundle")
            if ENDPOINT_ID_RE.search(data):
                raise TutorialError("host_url", f"{m} still names an endpoint_id, as a field or in words",
                                    hint="the recording install's KernelBox endpoint stays out of a "
                                         "tutorial bundle")
            if not m.endswith(".bin") and MODAL_ID_RE.search(data):
                raise TutorialError("host_id", f"{m} still names a Modal call or container id",
                                    hint="the recording account's Modal ids stay out of a tutorial bundle")
            if not m.endswith(".bin") and UUID_RE.search(data):
                raise TutorialError("host_uuid", f"{m} still names a GPU UUID",
                                    hint="the bundle keeps the GPU model, never the card")
            for root in roots:
                if root and len(root) > 1 and root.encode() in data:
                    raise TutorialError("host_path",
                                        f"{m} names the recording host's path {root}",
                                        hint="the bundle ships no host-local path; "
                                             "fix the writer that stored it")


def seed(cfg, kernel_dir, arch: Optional[str] = None,
         host_arch: Optional[str] = None, fallback: Optional[str] = None,
         name: Optional[str] = None) -> dict:
    """Seed one kernel's recorded captures into ``cfg``'s data dir.

    The kernel must be built here under the kernel's name, from the bundle's source:
    captures of another source are never labelled recorded. ``arch`` picks the recording
    (default ``choose_arch``). ``host_arch``, from a bake that fell back to another arch's
    build, is the arch the bake asked for, so a reader labels the build. ``name`` is the name the
    kernel is built under here when it is not its directory's (a starting kernel); the recording
    must be of that name, because its rows name their kernel."""
    kernel_dir = Path(kernel_dir)
    starting = name is not None
    name = name or kernel_dir.name
    asked_for = host_arch          # the bake's arch when it fell back (else None)
    host_arch = host_arch or getattr(cfg, "compile_only", None) or cfg.arch
    pick = _seed_pick(kernel_dir, arch, host_arch)
    manifest, members = load_bundle(kernel_dir, pick)
    if manifest.get("kernel") != name:
        raise TutorialError("bad_bundle", f"{name}: the {pick} recording in {kernel_dir.name}/ is of a kernel "
                            f"named {manifest.get('kernel')!r}", hint=f"record it again as {name}")
    # the patched build's SASS hash is on the version that an inline SASS apply's snapshot writes
    # after its reply, so a seed straight after the build joins it (build_identity reports the rest)
    with contextlib.suppress(Exception):
        _joined_working_state(cfg, name)
    ident = build_identity(cfg.data_dir, cfg.workdir, name)
    # a marked recording of the shipped source's earlier one: seeded, and every row says so
    mark = earlier_source(kernel_dir, manifest["source_sha256"], ident["source_sha256"])
    _check_seedable(name, manifest, members, ident, earlier=mark is not None)
    unverified = {"why": mark["why"], "rerecord": mark["rerecord"]} if mark else None
    # a recording made with another nvcc than the compile toolkit's, which the mark names
    old_nvcc = toolkit_mark(kernel_dir, manifest)
    sass_sha = manifest["build"].get("function_sass_sha256")
    build_match = pick == ident["arch"] and bool(sass_sha) and sass_sha == ident["function_sass_sha256"]
    arc = archive_id(manifest)
    # fallback: the build is the recording's arch because this host's arch refused it
    seeded = {"bundle": SCHEMA, "kernel": name, "arch": pick,
              "gpu": manifest.get("gpu"), "recorded_at": manifest.get("recorded_at"),
              "build_match": build_match, "host_arch": asked_for or ident["arch"],
              **({"archive": arc} if arc else {}),
              **({"fallback": str(fallback)[:300]} if fallback else {}),
              **({"unverified": unverified} if unverified else {}),
              **({"toolkit": old_nvcc} if old_nvcc else {})}
    # A starting kernel can keep its recorded results after its launch plan changes.
    # The captures retain their own launch, and build_match only describes the SASS.
    if starting:
        plans = manifest.get("plan_sha256", {})
        if any(p.stem in plans and sha256_hex(p.read_bytes()) != plans[p.stem] for p in kernel_dir.glob("*.toml")):
            seeded["earlier_plan"] = True
    sd = _Seeding(cfg, name, pick, manifest, members, ident, seeded)
    kept_power = _changed_power(sd, manifest, members)      # before any run row is replaced
    done = []
    for c in manifest["captures"]:
        row = json.loads(members[c["member"]])
        if c["kind"] in _SEED_KIND:
            done += _SEED_KIND[c["kind"]](sd, c, row)
    for c in manifest["captures"]:
        if c["kind"] == "timing":       # after the run rows, because a payload belongs to its stored run
            _seed_power(sd, c, json.loads(members[c["member"]]), kept_power)
    from .serve import catalog_ops
    if isinstance((catalog_ops.load_meta(cfg.data_dir).get(name) or {}).get("tutorial"), dict):
        # a re-seed of a tagged tutorial: its block follows what is seeded now
        tag_catalog(cfg, kernel_dir)                # (a starting kernel is never tagged a tutorial)
    return {"ok": True, "kernel": name, "arch": pick, "host_arch": asked_for or ident["arch"],
            "build_match": build_match, "recorded_at": manifest.get("recorded_at"),
            "gpu": manifest.get("gpu"), "seeded": done,
            **({"unverified": unverified} if unverified else {}),
            **({"toolkit": old_nvcc} if old_nvcc else {})}


def _seed_pick(kernel_dir: Path, arch: Optional[str], host_arch: str) -> str:
    """The recording to seed: ``arch`` when asked (still under own_recording_only), else the
    host's pick; refuses when there is none."""
    name = kernel_dir.name
    recorded = recorded_arches(kernel_dir)
    pick = arch or pick_recording(kernel_dir, host_arch)
    if arch and arch in recorded and arch not in standin_recordings(kernel_dir, host_arch, recorded):
        # an explicit pick obeys own_recording_only too
        own, why = own_recording_only(kernel_dir)
        raise TutorialError("no_recording",
                            f"{name}: the {arch} recording does not stand in for {host_arch} "
                            f"(build.json own_recording_only {sorted(own)}: {why})")
    if pick is None or pick not in recorded:
        here = None if arch else not_recorded_here(kernel_dir, host_arch)
        raise TutorialError("no_recording",
                            f"{name}: no recording for {arch or host_arch} "
                            f"(recorded: {recorded or 'none'})" + (f": {here}" if here else ""))
    return pick


def _check_seedable(name: str, manifest: dict, members: Dict[str, bytes], ident: dict,
                    earlier: bool = False) -> None:
    """The build here is the recorded one: same source (or, ``earlier``, the shipped source
    whose earlier one ``recorded/unverified.json`` names, seeded labelled unverified), same
    active patch kind, and the reference its source states, built for this build, when a capture traced it."""
    if ident["source_sha256"] != manifest["source_sha256"] and not earlier:
        raise TutorialError(
            "source_mismatch",
            f"{name}: the built source ({str(ident['source_sha256'])[:12]}) is not "
            f"the recorded one ({manifest['source_sha256'][:12]}); captures of "
            "another source are never shown as recorded",
            hint="rebuild from the tracked source, or record again")
    build = manifest["build"]
    if build.get("patch_kind") and ident["patch_kind"] != build["patch_kind"]:
        raise TutorialError(
            "not_built", f"{name}: the recording ran an {build['patch_kind']} patch "
            f"and this build's active patch is {ident['patch_kind'] or 'none'}",
            hint="run inline_sass on the build first")
    if not ident["ref_version_id"] and any(
            c["kind"] == "trace"
            and json.loads(members[c["member"]]).get("artifact") == twin_name(name)
            for c in manifest["captures"]):
        raise _no_ref_twin(name)


def _no_ref_twin(name: str) -> TutorialError:
    return TutorialError("not_built", f"{name}: the reference its source states is not built for its current build "
                         f"({twin_name(name)})",
                         hint="install the tutorial again: its install builds that reference")


class _Seeding:
    """What every capture of one bundle is seeded with: this host's build ids, the recorded
    ids mapped onto them (``idmap``), the ids minted for each capture (``ids``, derived from
    the bundle so seeding twice replaces the same rows) and the ``seeded`` block."""

    def __init__(self, cfg, name: str, pick: str, manifest: dict, members: Dict[str, bytes],
                 ident: dict, seeded: dict):
        from .versions import alias_version_id
        self.cfg, self.name, self.members, self.ident, self.seeded = (
            cfg, name, members, ident, seeded)
        pid = self.pid = ident["patch_id"]
        self.stack_version = f"p{pid}" if pid else "original"
        self.local_vids = (ident["version_id"],
                           *((alias_version_id(cfg.data_dir, f"patch:{name}:p{pid}"),)
                             if pid else ()))
        rid = manifest["build"].get("recorded_ids") or {}
        self.idmap = {rid[key]: ident[key] for key in ("version_id", "artifact_sha256",
                                                       "ref_version_id", "ref_artifact_sha256")
                      if rid.get(key) and ident.get(key)}
        # ids first: the ledger entry and profile record reference a run's id, a tdiff a
        # trace's. A recording of an earlier source also keys on this build's source, so the
        # upgrade to the shipped source never takes over the rows of the version it replaces.
        salt = (ident["source_sha256"],) if seeded.get("unverified") else ()
        self.ids = {}
        for c in manifest["captures"]:
            fn, kind = c["function"], c["kind"]
            if kind == "btrace":
                row = json.loads(members[c["member"]])
                for side in ("a", "b"):
                    old = row[side]["id"]
                    self.idmap[old] = self.ids[(fn, "btrace", side)] = derived_id(
                        "tr_", 20, name, pick, fn, "btrace", side, c["sha256"], *salt)
            elif kind != "timing":
                old = json.loads(members[c["member"]])["id"]
                prefix, n = ("tr_", 20) if kind == "trace" else ("rn_", 24)
                self.idmap[old] = self.ids[(fn, kind)] = derived_id(
                    prefix, n, name, pick, fn, kind, c["sha256"], *salt)
        # what is there already under these ids: a seed replaces only a row of its own that
        # nobody changed since (seed_owns)
        wanted = set(self.ids.values())
        self.had = {r["id"]: r for r in _runs_strict(cfg) if r.get("id") in wanted}
        self.fn_here = _functions_here(cfg.data_dir, name, {c["function"] for c in manifest["captures"]})

    def ours(self, rid: str) -> bool:
        """Whether the row ``rid`` is the seed's to write: absent, or its own (seed_owns)."""
        have = self.had.get(rid)
        return have is None or seed_owns(have)

    def payload(self, c: dict, role: str) -> bytes:
        return self.members[next(p["member"] for p in c["payloads"] if p["role"] == role)]

    def run_row(self, row: dict, **extra) -> dict:
        row = remap_ids(row, self.idmap)
        row.update(artifact=self.name, version_id=self.ident["version_id"], patch_id=self.pid,
                   stack_version=self.stack_version, seeded=self.seeded, **extra)
        if row.get("function") in self.fn_here:
            row["function"] = self.fn_here[row["function"]]
        return row


def _functions_here(data_dir: str, name: str, recorded) -> Dict[str, str]:
    """What this build calls each function a recording names -> {recorded name: name here}. A recording names a
    function as its recorder asked for it, which for a C++ kernel may be the plain name (saxpy), while the page and
    the serve's lists know a function by its symbol in the build (_Z5saxpyifPKfPf) and show a run or a timing only
    under that name. A name the build holds as it is (every extern "C" kernel's) stays, and so does one that reads
    as none or as several of the build's symbols, or when the build cannot be read."""
    out = {fn: fn for fn in recorded}
    with contextlib.suppress(Exception):
        from . import versions
        from .entries import resolve_among
        if not data_dir:
            return out
        # read through the store, not the serve's listing_src.current_file and artifact_parse.load: this module
        # is outside serve/, whose imports may only fall (tests/test_serve_import_ratchet.py). The store's reader
        # refuses a file outside the data dir (a link planted as <name>.json), as current_file does.
        symbols = sorted(versions.read_artifact(data_dir, name)["functions"])
        for fn in recorded:
            if fn not in symbols:
                out[fn] = resolve_among(symbols, fn)[0] or fn
    return out


def _runs_strict(cfg) -> list:
    """The run catalog's rows; an unreadable catalog raises (the seed then fails, never
    writing over what it could not read)."""
    from lineinfo_split.items.run_items import kernel_rows
    from . import items
    return kernel_rows(cfg.data_dir, cfg.name) if hasattr(cfg,'name') else [
        row for doc in items.list_items(cfg.data_dir, 'run') for row in [doc['meta']]]


def _with_files(row: dict, files) -> dict:
    """``row`` stamped, with the sha256 of each seeded file it names."""
    return seed_stamped({**row, "seeded_files": {rel: sha256_hex(data) for rel, data, _ in files}})


def _files_are_seeds(data_dir: str, have: Optional[dict], files) -> bool:
    """Whether the seed may publish ``files`` [(reference, bytes)] in place of the item files
    those references open now: each one is missing, holds those bytes, or holds the bytes the
    seed-owned row ``have`` records for it. Exact content, never the name: a link, a non-file or
    other bytes is somebody's, so the item stays."""
    from .tutorial_bundle import _recorded_file_sha
    for rel, data in files:
        p = data_path(data_dir, rel)
        if p is None or not os.path.lexists(p):
            continue
        if os.path.islink(p) or not os.path.isfile(p):
            return False
        try:
            with open(p, "rb") as f:
                cur = f.read()
        except OSError:
            return False
        if cur != data and not (have is not None and seed_owns(have)
                                and _recorded_file_sha(have, rel) == sha256_hex(cur)):
            return False
    return True


def _keeps(data_dir: str, files):
    """The ``keep`` of a seed's write: the row under the id is somebody's, or a file it names
    is (_files_are_seeds). Asked under the store's lock, with the write."""
    return lambda have: have is not None and (
        not seed_owns(have) or not _files_are_seeds(data_dir, have, files))


def _kept(kind: str, fn: str, rid) -> dict:
    return {"kind": kind, "function": fn, "id": rid, "kept": "changed since it was seeded"}


class _RowKept(Exception):
    """The run row under a seed's id is somebody's now: its capture is not published either."""


def _seed_run(sd: _Seeding, c: dict, row: dict) -> List[dict]:
    """A run or profile record; a profile's per-instruction page is the run's page capture,
    published after the run as a live profile stores it."""
    from . import captures
    from .captures import page_capture_id
    from .serve.run import persist_run_record
    kind, fn = c["kind"], c["function"]
    cfg, name = sd.cfg, sd.name
    new = sd.run_row(row, id=sd.ids[(fn, kind)])
    page = None
    if kind == "profile" and isinstance(new.get("profile"), dict):
        new["profile"].update(run_id=new["id"], artifact=name,
                              version_id=sd.ident["version_id"],
                              patch_id=sd.pid, stack_version=sd.stack_version)
    if kind == "profile" and any(p["role"] == "source" for p in c["payloads"]):
        from .serve.profile_reports import SOURCE_EXT, report_filename
        doc = remap_ids(json.loads(sd.payload(c, "source")), sd.idmap)
        doc.update({k: v for k, v in (("patch_id", sd.pid), ("stack_version", sd.stack_version))
                    if k in doc})
        doc["seeded"] = sd.seeded
        data = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
        fname = report_filename(name, fn, sd.stack_version, new["id"], SOURCE_EXT)
        page = (fname, data)
        new["source"] = {**(new.get("source") or {}), "stored": True,
                         "filename": fname, "bytes": len(data),
                         "sha256": sha256_hex(data)}
    from . import items
    iid = page_capture_id(new["id"])
    seeded = [] if page is None else [(items.ref(captures.CAPTURE, iid, page[0]), page[1])]
    try:
        with captures.run_capture(cfg.data_dir, new["id"], captures.NCU, kernel=name, iid=iid,
                                  meta={"role": "page", "run_id": new["id"]}) as st:
            if page is not None:
                st.add(*page)
            if not sd.ours(new["id"]) or persist_run_record(
                    cfg, _with_files(new, [(r, d, {}) for r, d in seeded]), run_id=new["id"],
                    keep=_keeps(cfg.data_dir, seeded)) is None:
                raise _RowKept
    except _RowKept:
        return [_kept(kind, fn, new["id"])]
    if page is not None and st.doc is None:
        return [_kept(kind, fn, new["id"])]     # the run went again before its page landed
    return [{"kind": kind, "function": fn, "id": new["id"]}]


def _seed_measured(sd: _Seeding, c: dict, row: dict) -> List[dict]:
    """A ktime or sasstrace run: its row, and its document (a sasstrace's records beside it) as the
    run's capture item, published after the run as the live ktime and sass_trace ops store it, so a
    delete, retention and a pack all reach it."""
    from . import captures, items
    from .serve.run import persist_run_record
    kind, fn, cfg = c["kind"], c["function"], sd.cfg
    rid_new = sd.ids[(fn, kind)]
    typ, doc_name = ((captures.KTIME, captures.KTIME_DOC) if kind == "ktime"
                     else (captures.SASSTRACE, captures.SASSTRACE_DOC))
    ref_doc = items.ref(captures.CAPTURE, rid_new, doc_name)
    doc = json.loads(sd.payload(c, "doc"))
    payloads = []
    if kind == "ktime":
        doc.update(patch_id=sd.pid, stack_version=sd.stack_version, seeded=sd.seeded)
        for sm in doc.get("shards") or []:
            sm.pop("patch_id", None)
            sm.pop("cubin_file", None)
        extra = {"ktime_file": ref_doc, "shard_patch_ids": []}
    else:
        ref_bin = items.ref(captures.CAPTURE, rid_new, captures.SASSTRACE_RECORDS)
        doc.pop("patch_id", None)           # the instrumented cubin: not shipped
        doc.pop("cubin_file", None)
        doc.update(patch_base=sd.pid, stack_version=sd.stack_version,
                   records_file=ref_bin, seeded=sd.seeded)
        extra = {"sasstrace_file": ref_doc, "records_file": ref_bin}
        payloads.append((captures.SASSTRACE_RECORDS, ref_bin, sd.payload(c, "records")))
    set_measured_here(cfg.data_dir, doc, sd.idmap, sd.local_vids, kernel=sd.name)
    payloads.append((doc_name, ref_doc, json.dumps(doc, separators=(",", ":")).encode()))
    new = sd.run_row(row, id=rid_new, **extra)
    if kind == "sasstrace":
        new.pop("instrumented_patch_id", None)
    set_measured_here(cfg.data_dir, new, {}, sd.local_vids, kernel=sd.name)  # run_row remapped it
    try:
        with captures.run_capture(cfg.data_dir, rid_new, typ, kernel=sd.name) as st:
            for name, _ref, data in payloads:
                st.add(name, data)
            # re-persisting the seed's own row takes its older capture with it, so only while
            # that capture's files are the seed's too
            seeded = [(ref, data) for _n, ref, data in payloads]
            if persist_run_record(cfg, _with_files(new, [(r, d, {}) for r, d in seeded]),
                                  run_id=rid_new, keep=_keeps(cfg.data_dir, seeded)) is None:
                raise _RowKept
    except _RowKept:
        return [_kept(kind, fn, rid_new)]
    if st.doc is None:
        return [_kept(kind, fn, rid_new)]   # the run went again before its document landed
    return [{"kind": kind, "function": fn, "id": rid_new}]


def _seed_timing(sd: _Seeding, c: dict, row: dict) -> List[dict]:
    """A bench-ledger entry; the reference's side of a compare goes beside it as the ref row a
    live compare writes (serve/ledger_ops.py), since the twin is part of its kernel."""
    from .serve.ledger_ops import bench_ledger_path, is_ref_entry, locked_ledger
    fn, name, ident = c["function"], sd.name, sd.ident
    entry = remap_ids(row, sd.idmap)
    entry.update(version_id=ident["version_id"], patch_id=sd.pid, seeded=sd.seeded, function=sd.fn_here[fn])
    entries = [entry]
    kept = []
    if any(p["role"] == "ref" for p in c["payloads"]):
        if not ident["ref_version_id"]:
            raise _no_ref_twin(name)
        ref = remap_ids(json.loads(sd.payload(c, "ref")), sd.idmap)
        ref.update(version_id=ident["version_id"], ref_version_id=ident["ref_version_id"], patch_id=0,
                   side="ref", patch="ref", seeded=sd.seeded, function=sd.fn_here[fn])
        entries.append(ref)
    path = bench_ledger_path(sd.cfg.workdir, name)
    for new_entry in entries:
        # a compare's two rows share their run and function: the side tells them apart
        key = (new_entry.get("run_id"), sd.fn_here[fn], is_ref_entry(new_entry))
        with locked_ledger(path) as idx:
            ledger_readable(path)
            idx.setdefault("schema", "lineinfo-split/bench_ledger@1")
            idx["name"] = name
            same = [e for e in idx["entries"] if isinstance(e, dict) and e.get("seeded")
                    and (e.get("run_id"), e.get("function"), is_ref_entry(e)) == key]
            if not all(seed_owns(e) for e in same):
                kept.append(name)                    # somebody changed it since: it stays
                continue
            idx["entries"] = [e for e in idx["entries"] if not any(e is x for x in same)
                              ] + [seed_stamped(new_entry)]
    if kept:
        return [_kept("timing", fn, entry.get("run_id"))]
    return [{"kind": "timing", "function": fn, "id": entry.get("run_id")}]


def _power_docs(sd: _Seeding, c: dict, row: dict) -> Tuple[Optional[str], List[Tuple[str, dict]]]:
    """``(the seeded run's id, [(role, document)])``: the timing capture's power payloads as this seed
    writes them, with the run id and kernel name this host's. No run id when the row names none."""
    from .items import run_payloads
    rid = remap_ids(row, sd.idmap).get("run_id")
    if not isinstance(rid, str):
        return None, []
    docs = []
    for p in c["payloads"]:
        if p["role"] in run_payloads.POWER_ROLES:
            doc = remap_ids(json.loads(sd.payload(c, p["role"])), sd.idmap)
            doc.update(run_id=rid, name=sd.name)
            docs.append((p["role"], doc))
    return rid, docs


def _changed_power(sd: _Seeding, manifest: dict, members: dict) -> Dict[Tuple[str, str], bytes]:
    """``{(run id, role): bytes}`` of each power payload a seeded run already holds that differs from
    what this seed writes. Somebody changed it, and replacing the run row takes its payloads with it,
    so :func:`_seed_power` puts these bytes back rather than the recording's."""
    import gzip
    from .items import run_payloads
    kept = {}
    for c in manifest["captures"]:
        if c["kind"] != "timing":
            continue
        rid, docs = _power_docs(sd, c, json.loads(members[c["member"]]))
        for role, doc in docs:
            item = run_payloads.newest(sd.cfg.data_dir, rid, role)
            if item is None:
                continue
            with contextlib.suppress(OSError):
                with open(run_payloads.file_path(sd.cfg.data_dir, item), "rb") as f:
                    data = f.read()
                with contextlib.suppress(ValueError, EOFError):
                    if json.loads(gzip.decompress(data)) == doc:
                        continue
                kept[(rid, role)] = data
    return kept


def _seed_power(sd: _Seeding, c: dict, row: dict, kept: Dict[Tuple[str, str], bytes]) -> None:
    """The timed run's power payloads, its phased interval table and raw power series, each published
    as a payload of the seeded run, so the Power card reads them by the seeded run's id as it reads a
    live run's (serve/power_ops.py). A run row that is not the seed's to write gets none, and a payload
    somebody changed (``kept``, :func:`_changed_power`) goes back as they left it."""
    import gzip
    from .items import run_payloads
    rid, docs = _power_docs(sd, c, row)
    if rid is None or not sd.ours(rid):
        return
    for role, doc in docs:
        data = kept.get((rid, role)) or gzip.compress(json.dumps(doc).encode("utf-8"), mtime=0)
        run_payloads.publish_bytes(sd.cfg.data_dir, sd.name, rid, role, rid + run_payloads.POWER_SUFFIX[role], data)


def _seed_traces(sd: _Seeding, c: dict, row: dict) -> List[dict]:
    """A trace, or a btrace's two traces and their diff, as capture and compare items (the rows
    of the tindex view, captures.py)."""
    from . import captures, items
    kind, fn, name, ident, cfg = c["kind"], c["function"], sd.name, sd.ident, sd.cfg
    sides = (("a", "a"), ("b", "b")) if kind == "btrace" else ((None, "trace"),)
    done = []
    for side, role in sides:
        r = row[side] if side else row
        tid = sd.ids[(fn, kind, side)] if side else sd.ids[(fn, kind)]
        art = r.get("artifact")
        is_ref = art == twin_name(name)
        vid = ident["ref_version_id"] if is_ref else ident["version_id"]
        asha = ident["ref_artifact_sha256"] if is_ref else ident["artifact_sha256"]
        t = remap_ids(json.loads(sd.payload(c, role)), sd.idmap)
        t.update(version_id=vid, artifact_sha256=asha, seeded=sd.seeded)
        body = trace_dump(t)
        fname = f"{art}__{r.get('kernel')}.{tid[3:13]}.trace.json"
        nr = remap_ids(r, sd.idmap)
        nr.update(id=tid, version_id=vid, artifact_sha256=asha,
                  file=items.ref(captures.CAPTURE, tid, fname),
                  trace_sha256=sha256_hex(body), seeded=sd.seeded)
        if not _replace_seeded(cfg, captures.CAPTURE, tid, captures.TRACE, [(fname, body, {})],
                               nr, kernel=art):
            done.append(_kept(kind, fn, tid))
            continue
        done.append({"kind": kind, "function": fn, "id": tid})
    if kind == "btrace":
        td = remap_ids(row["tdiff"], sd.idmap)
        diff = remap_ids(json.loads(sd.payload(c, "tdiff")), sd.idmap)
        diff["seeded"] = sd.seeded
        fname = f"{name}__{fn}.{sha256_hex(td['a_trace_id'].encode())[:10]}.btdiff.json"
        iid = captures.cli_id("td_", fname)          # as captures.publish_tdiff names a diff
        body = json.dumps(diff, sort_keys=True, separators=(",", ":")).encode()
        a, b = sd.ids[(fn, kind, "a")], sd.ids[(fn, kind, "b")]
        td.update(file=items.ref(captures.COMPARE, iid, fname), version_id=ident["version_id"],
                  a_trace_id=a, b_trace_id=b, seeded=sd.seeded)
        if not _replace_seeded(cfg, captures.COMPARE, iid, captures.TDIFF, [(fname, body, {})],
                               td, kernel=name,
                               refs=[(captures.CAPTURE, a), (captures.CAPTURE, b)]):
            done.append(_kept("tdiff", fn, fname))
    return done


def _replace_seeded(cfg, kind: str, iid: str, typ: str, files, row: dict, *, kernel: str,
                    refs=()) -> bool:
    """Publish seeded ``row`` (stamped here, each file's sha256 keyed by its item reference) and
    its ``files`` [(name, bytes, kw)] as item ``kind/iid`` in place of the one there: False, writing
    nothing, when that one is no longer the seed's own, by its row or by a file's bytes
    (_files_are_seeds). The ownership question and the replacement are one step under the store's
    lock (captures.publish ``keep``), so an item somebody publishes under the id meanwhile is never
    written over."""
    from . import captures, items
    seeded = [(items.ref(kind, iid, n), data) for n, data, _kw in files]
    stamped = _with_files(row, [(r, d, {}) for r, d in seeded])
    return captures.publish(cfg.data_dir, kind, iid, typ, {n: data for n, data, _kw in files},
                            row=stamped, kernel=kernel, refs=refs, replace=True,
                            keep=_keeps(cfg.data_dir, seeded)) is not None


#: how each capture kind is seeded
_SEED_KIND = {"run": _seed_run, "profile": _seed_run, "ktime": _seed_measured,
              "sasstrace": _seed_measured, "timing": _seed_timing,
              "trace": _seed_traces, "btrace": _seed_traces}


def _op(name: str):
    from .serve import load_server, op_table
    load_server()
    return op_table.op_handler(name)


def build_kernel(cfg, kernel_dir, name: Optional[str] = None, run=None, rewrite=None) -> List[dict]:
    """Build one tutorial kernel through the serve's own op functions, in process:
    recompile, its patch, the reference its source states (REF_STEP, never pinned), then one plan per function
    on the kernel, which its twin launches with. A kernel whose plan sets [defines] or [sass_defines] also saves
    its plans right after the first recompile and is compiled again before the patch, so both reach the build. ``name``
    builds it under another name (starting_kernels.py); the files are the directory's either
    way. ``run(op, body) -> (code, reply)`` sends each step another way, such as a serve's
    own dispatch, and ``rewrite(filename, text) -> text`` changes each file's text first (the
    starting kernels' renames). A kernel built already whose saved plan sets defines builds the same way, since
    its first recompile reads that plan (_saved_plan_defines). Raises on a refusal."""
    kernel_dir = Path(kernel_dir)
    name = name or kernel_dir.name
    rewrite = rewrite or (lambda filename, text: text)
    source = rewrite(f"{kernel_dir.name}.cu", (kernel_dir / f"{kernel_dir.name}.cu").read_text(encoding="utf-8"))
    build = kernel_build(kernel_dir)
    # launch_spec before recompile, so a later rebuild from the UI compiles the same way
    steps = [("launch_spec", {"name": name, "build": build})] if build else []
    recomp = {"name": name, "source": source, "need_ptx": False}
    if getattr(cfg, "force_arch", False) and getattr(cfg, "arch", None):
        recomp["arch"] = cfg.arch
    plans = [(fn, rewrite(f"{fn}.toml", (kernel_dir / f"{fn}.toml").read_text(encoding="utf-8")))
             for fn in kernel_functions(kernel_dir)]
    # the twin launches with these too (serve/plan_names.py:plan_owner)
    plan_steps = [("plan", {"name": name, "function": fn, "source": plan}) for fn, plan in plans]
    steps.append(("recompile", recomp))
    if any(_plan_defines(plan) for _fn, plan in plans) or _saved_plan_defines(cfg, name):
        # A plan's [defines] reach the compile, and its [sass_defines] the patch's #NAME rows, only once it is
        # the kernel's plan, and a plan is saved on a built kernel: so build, save the plans, build again.
        # A plan saved before sets them for the first build, so that one is built again too: an upgrade whose
        # plans drop them, or the rollback of one that failed after saving its own.
        steps += plan_steps + [("recompile", recomp)]
    steps += [(op, {"name": name}) for op in twin_ops(source)]
    if has_twin(source):
        steps.append((REF_STEP[0], {"name": name, **REF_STEP[1]}))
    # last in every case, so the plans are recorded against the state the install ends on (serve/plan_versions.py),
    # which a reset to "original" brings back with them
    steps += plan_steps
    out, built = [], {}
    for op, body in steps:
        if op == "inline_sass":
            # the patch is for the state the recompile made. Not checkout_ops.expect_now: this module is
            # outside serve/, whose imports may only fall (tests/test_serve_import_ratchet.py)
            body = dict(body, expect={"version": built.get("version_id"), "patch_version": None})
        code, reply = run(op, body) if run is not None else _op(op)(cfg, body)
        built = reply if op == "recompile" and isinstance(reply, dict) else built
        _step_refused(name, op, code, reply)
        why = ref_step_error(reply) if op == REF_STEP[0] else None
        if why:
            # the reference did not build, so the tutorial would have none: say the twin's words
            raise TutorialError("build_failed", f"{name}: its reference did not build: {why}", op="ref_twin")
        out.append({"op": op, "elapsed_ms": reply.get("elapsed_ms")})
    return out


def _saved_plan_defines(cfg, name: str) -> bool:
    """Whether a plan the kernel ``name`` has saved sets [defines] or [sass_defines], which its next build reads.
    False when ``cfg`` names no work dir, as for a build sent to a running serve."""
    workdir = getattr(cfg, "workdir", None)
    if not workdir:
        return False
    try:
        return any(_plan_defines(p.read_text(encoding="utf-8")) for p in Path(workdir, name, "plans").glob("*.toml"))
    except (OSError, ValueError):                # ValueError: a file that is not UTF-8 (its plan step refuses it)
        return False


def _plan_defines(plan: str) -> bool:
    """Whether a TOML plan sets any [defines] or [sass_defines], which the build and the patch read from the
    kernel's saved plan (build_kernel). A plan that does not parse says no: its plan step refuses it."""
    try:
        doc = tomllib.loads(plan)
    except tomllib.TOMLDecodeError:
        return False
    return bool(doc.get("defines") or doc.get("sass_defines"))


def _step_refused(name: str, op: str, code, reply) -> None:
    """Raise TutorialError in the step's own words when one build step of ``name`` refused (a plan
    that evaluates broken counts)."""
    if isinstance(reply, dict) and reply.get("ok") and not (op == "plan" and reply.get("broken")):
        return
    if op == "inline_sass" and isinstance(reply, dict):
        # The page's words leave out the engine's own. Keep those in the log.
        print(f"{name}: inline SASS stopped at {reply.get('stage')}. "
              + json.dumps(reply.get("detail"), default=str)[:4000], file=sys.stderr, flush=True)
        # some callers keep only str(e), and a scheduling refusal's fix is in its hint
        from .inline_sass.errors import refusal_words
        words = refusal_words(reply)
    else:
        words = (reply or {}).get('error') or (reply or {}).get('eval') or reply
    raise TutorialError("build_failed", f"{name}: {op} refused (HTTP {code}): {words}", op=op)


def build_template(cfg, template: str, name: str, run=None) -> List[dict]:
    """Create a starting kernel through the same op as the New kernel dialog."""
    body = {"name": name, "template": template}
    code, reply = run("kernel_new", body) if run is not None else _in_scope(cfg, "kernel_new", body)
    _step_refused(name, "kernel_new", code, reply)
    return [{"op": "kernel_new", "elapsed_ms": reply.get("elapsed_ms")}]


def import_kernel(cfg, build_dir, name: str) -> List[dict]:
    """Put one kernel a DSL built elsewhere into a workspace as ``name`` (starting_kernels.py), the way an
    import does: nothing is compiled, so its PTX and SASS are the DSL's own and stay the build of record.
    ``build_dir`` holds the capture's import bundle in ``bundle/`` (cubin, PTX, IR, the DSL source and a
    captured launch, docs/IMPORT_BINARY.md §3) and one launch plan per function beside it
    (``<function>.toml``). Both go through the serve's own ops in this process with ``cfg``, since the name
    is no request key of the import (serve/import_ops.py:_op_import_binary). Raises on a refusal, the
    launch's included: without its launch an imported kernel cannot run."""
    import base64
    from ._capture import bundle_module
    B = bundle_module()
    build_dir = Path(build_dir)
    # a release's compileall leaves bytecode beside the bundle's Python source, which the import rightly refuses as
    # a file bundle.json does not name: it is this tree's, not the build's
    files = {p: raw for p, raw in B.read_bundle_files(build_dir / "bundle").items()
             if "__pycache__" not in p.split("/")}
    data = B.tar_bytes(files)
    code, reply = _op("import_binary")(cfg, {"bundle_b64": base64.b64encode(data).decode("ascii")}, name=name)
    _step_refused(name, "import_binary", code, reply)
    launch = reply.get("launch")
    if isinstance(launch, dict) and not launch.get("ok"):
        raise TutorialError("build_failed", f"{name}: its captured launch was refused: "
                            f"{launch.get('error') or launch}", op="import_launch")
    out = [{"op": "import_binary", "elapsed_ms": reply.get("elapsed_ms")}]
    for plan in sorted(build_dir.glob("*.toml")):
        body = {"name": name, "function": plan.stem, "source": plan.read_text(encoding="utf-8")}
        code, reply = _op("plan")(cfg, body)
        _step_refused(name, "plan", code, reply)
        out.append({"op": "plan", "elapsed_ms": reply.get("elapsed_ms")})
    return out


def _in_scope(cfg, op: str, body: dict):
    """One step in process, as a serve's op worker runs it: in one memo batch and in its kernel's own
    scope (product_cache.scope), so the compile's verified record lands in the kernel's verdict store,
    where the serve's memo replay of the same build looks for it (recompile._verified_here). Out of
    scope, the starting install's builds were never replayed and a person's first Build compiled again
    (starting_kernels._noting). Without the batch every tool memo was rebuilt per call (0.7 s more an
    inline SASS step)."""
    from rsi_core import serve_mode
    from . import product_cache
    with serve_mode.batch_memo(), product_cache.scope(cfg.data_dir, cfg.workdir, body.get("name")):
        return _op(op)(cfg, body)


def _tour_order(kernel_dir: Path, tutorial_dir=None) -> Optional[int]:
    """The ``order`` tour.json gives this tutorial (beside it, else the tutorial set's), or
    None."""
    roots = [kernel_dir.parent] + ([Path(tutorial_dir)] if tutorial_dir else []) + [default_tutorial_dir()]
    for tour in (r / "tour.json" for r in roots):
        try:
            doc = json.loads(tour.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        got = next((t.get("order") for t in (doc.get("tutorials") or [] if isinstance(doc, dict) else [])
                    if isinstance(t, dict) and t.get("name") == kernel_dir.name), None)
        if isinstance(got, int) and not isinstance(got, bool) and got > 0:
            return got
    return None


def registry_unreadable(tutorial_dir=None) -> Optional[str]:
    """Why the registry that names the tutorials cannot be read, or None. Discovery
    (_tour_order) skips a tour.json it cannot read and so finds no tutorial at all, which an
    offer would take as every tutorial retired. The set's own tour.json counts, else the
    shipped one that _tour_order falls back to."""
    for p in dict.fromkeys((_root(tutorial_dir) / "tour.json", default_tutorial_dir() / "tour.json")):
        if not p.exists():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return f"registry_unreadable: {p} cannot be read ({type(e).__name__}: {e})"
        if not (isinstance(doc, dict) and isinstance(doc.get("tutorials"), list)):
            return f"registry_unreadable: {p} holds no tutorials list"
        return None
    return f"registry_unreadable: no tour.json in {_root(tutorial_dir)}"


def _header(kernel_dir: Path, tutorial_dir=None) -> Optional[dict]:
    """``{order, of, title}`` of a tutorial header line, or None. The order is the tour's,
    else a legacy header's N; never the header's M."""
    try:
        first = (kernel_dir / f"{kernel_dir.name}.cu").read_text(
            encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return None
    m = TUTORIAL_HEADER_RE.search(first)
    if not m or m.group(2) != kernel_dir.name:
        return None
    order = _tour_order(kernel_dir, tutorial_dir) or (int(m.group(1)) if m.group(1) else None)
    if order is None:
        return None
    title = m.group(3).strip()
    return {"order": order, "of": order, "title": title[:1].upper() + title[1:]}


def tutorial_info(kernel_dir) -> Optional[dict]:
    """``{order, of, title}`` from the kernel's first line, or None. ``of`` counts the
    tutorials in the shipped registry (at least the order)."""
    kernel_dir = Path(kernel_dir)
    info = _header(kernel_dir)
    if info is None:
        return None
    try:
        shipped = len(tutorial_kernels(kernel_dir.parent))
    except OSError:
        shipped = 0
    info["of"] = max(info["of"], info["order"], shipped)
    return info


def _catalog_ops():
    from .serve import catalog_ops
    return catalog_ops


def tag_catalog(cfg, kernel_dir, info: Optional[dict] = None, tutorial_dir=None) -> Optional[dict]:
    """Tag the kernel as a tutorial in ``kernel_meta.json``: ``tags: ["tutorial"]``,
    ``tutorial: {order, of, title}`` and ``not_recorded`` when this serve's arch shows no
    recording of it."""
    catalog_ops = _catalog_ops()
    info = info or tutorial_info(kernel_dir)
    if info is None:
        # Older demos remain installed, including edited copies, as ordinary kernels. Only
        # a row this function tagged carries the tutorial block (the kernel_meta op takes
        # tags, never it), so a user's own kernel under a retired demo's name keeps the
        # "tutorial" tag its user set, as in untag_retired.
        previous = catalog_ops.load_meta(cfg.data_dir).get(Path(kernel_dir).name) or {}
        if not isinstance(previous, dict) or "tutorial" not in previous:
            return None
        with catalog_ops.locked_meta_row(cfg.data_dir, Path(kernel_dir).name) as row:
            if "tutorial" in row:
                row.pop("tutorial", None)
                row["tags"] = [t for t in row.get("tags") or [] if t != "tutorial"]
        return None
    arch = getattr(cfg, "compile_only", None) or cfg.arch
    here = not_recorded_here(kernel_dir, arch)
    shipped = _root(tutorial_dir) / Path(kernel_dir).name
    if not here and not own_recording_only(kernel_dir)[0] and shipped.is_dir() \
            and Path(kernel_dir).resolve() != shipped.resolve():
        # a saved prior version carries no policy: the shipped tutorial's applies
        here = not_recorded_here(shipped, arch)
    info = {k: v for k, v in info.items() if k != "not_recorded"}
    if here:
        info["not_recorded"] = here
    name = Path(kernel_dir).name
    with catalog_ops.locked_meta_row(cfg.data_dir, name) as row:
        row["tags"] = sorted(set(row.get("tags") or []) | {"tutorial"})
        row["tutorial"] = info
    return info


def untag_retired(cfg, tutorial_dir=None) -> List[str]:
    """Remove the tutorial tag and block from each catalog row whose name the registry no longer
    holds, as tag_catalog does for a retired demo whose directory remains. A renamed tutorial
    leaves no directory to visit, so without this its old row would stay in the Tutorials group
    beside the new name. The kernel, its source, edits and history stay as an ordinary kernel.
    -> the names untagged."""
    catalog_ops = _catalog_ops()
    current = {d.name for d in tutorial_kernels(tutorial_dir)}
    # only tag_catalog writes the block (the kernel_meta op takes tags, never it), so a
    # "tutorial" tag a user set on a kernel of their own stays
    if not any(n not in current and isinstance(row, dict) and "tutorial" in row
               for n, row in catalog_ops.load_meta(cfg.data_dir).items()):
        return []
    gone = []
    for name, previous in catalog_ops.load_meta(cfg.data_dir).items():
        if name in current or not isinstance(previous, dict) or "tutorial" not in previous:
            continue
        with catalog_ops.locked_meta_row(cfg.data_dir, name) as row:
            if "tutorial" not in row:
                continue
            row.pop("tutorial", None)
            row["tags"] = [t for t in row.get("tags") or [] if t != "tutorial"]
            gone.append(name)
    return sorted(gone)


def tutorial_kernels(tutorial_dir=None) -> List[Path]:
    """Every registered tutorial with a source header, including sources-only tutorials."""
    return [d for d in sorted(_root(tutorial_dir).iterdir())
            if d.is_dir() and _header(d, tutorial_dir) is not None]


def installed_kernels(tutorial_dir=None) -> List[Path]:
    """Tutorials and the older recorded demos kept as ordinary kernels."""
    active = set(tutorial_kernels(tutorial_dir))
    return [d for d in sorted(_root(tutorial_dir).iterdir())
            if d.is_dir() and (d in active or recorded_arches(d))]


def tutorial_dirs(tutorial_dir=None) -> List[Path]:
    """Every tutorial kernel directory whose ``<name>.cu`` has a tutorial header, recorded
    or not."""
    return tutorial_kernels(tutorial_dir)


def bake(out_dir, arch: str, *, tutorial_dir=None,
         kernels: Optional[List[str]] = None, unrecorded: bool = False,
         sources_only: bool = False) -> dict:
    """Build and seed every recorded tutorial kernel into ``<out_dir>/data`` and
    ``<out_dir>/work`` for ``arch``. No GPU, no network. ``unrecorded`` also builds the
    tutorials with no recording yet (nothing seeded): a check, never an image's bake.
    ``sources_only`` builds and tags each one and seeds nothing. It records the store as
    sources-only before the first build, so no later offer seeds a recording into it even when
    this bake fails part-way or builds only ``kernels``; each tutorial joins the record's names
    only once it is built, so one whose build failed is neither offered nor deleted, and a later
    offer installs it."""
    out_dir = os.path.abspath(str(out_dir))
    with _offline():
        cfg = offline_config(os.path.join(out_dir, "data"), os.path.join(out_dir, "work"), arch)
        dirs = tutorial_dirs(tutorial_dir) if unrecorded else installed_kernels(tutorial_dir)
        if kernels:
            dirs = [d for d in dirs if d.name in set(kernels)]
            missing = sorted(set(kernels) - {d.name for d in dirs})
            if missing:
                raise TutorialError("no_recording",
                                    f"no recorded tutorial kernel named {missing}"
                                    + ("" if unrecorded else " (--unrecorded builds one "
                                       "with no recording yet)"))
        # a fresh out dir becomes an item store before anything is written, because the
        # sources-only record goes in before the first build makes the store
        from . import items
        items.ensure_layout(cfg.data_dir)
        progress = install_progress(cfg.data_dir, sources_only=True) if sources_only else None
        rows = []
        for d in dirs:
            rows.append(_bake_kernel(cfg, d, arch, sources_only=sources_only))
            if progress is not None:
                progress(rows[-1])
        report = {"schema": "tutorial-bake@1", "bundle": SCHEMA, "arch": arch,
                  "default": DEFAULT_KERNEL,
                  **({"sources_only": True} if sources_only else {}),
                  "kernels": rows}
        if DEFAULT_KERNEL not in {k.get("kernel") for k in report["kernels"]}:
            report["default"] = None
        if not kernels and not unrecorded:
            # a whole bake is the whole set offered: `offer` has nothing left to do
            names = sorted(k["kernel"] for k in report["kernels"])
            fb = {k["kernel"]: k["fallback"] for k in report["kernels"] if k.get("fallback")}
            write_offered(cfg.data_dir, {"set": set_hash(tutorial_dir), "names": names,
                                         "installed": names, "failed": [],
                                         **({"fallback": fb} if fb else {}),
                                         **({"sources_only": True} if sources_only else {}),
                                         "at": now_utc()})
        write_atomic(os.path.join(out_dir, "tutorial_bake.json"), json_bytes(report))
        return report


def install_progress(data_dir: str, sources_only: bool = False):
    """Record the tutorials a build outside an offer installs (a sources-only bake, or
    scripts/install_tutorial.py), keeping what the record holds -> a callback that adds each
    built tutorial's report row to the record's names, as an offer's install does. Without the
    record, the first offer guessed from the tutorials still built from their own source and
    brought back the ones the user had deleted. A build that fails leaves its tutorial
    out of both ``names`` and ``installed``, so a later offer installs it rather than taking it
    for deleted. One that succeeds ends an earlier offer's failed or cut-off install of it, as
    the offer's own success does. Each call reads the record again, because the serve may change
    it while the script runs (a kernel delete, an offer). With ``sources_only`` the store is
    recorded as sources-only now, before any build; that policy is its own key,
    apart from the names."""
    os.makedirs(data_dir, exist_ok=True)
    if sources_only:
        rec = read_offered(data_dir) or {}
        write_offered(data_dir, {**rec, "names": sorted(set(rec.get("names") or [])),
                                 "installed": sorted(set(rec.get("installed") or [])),
                                 "sources_only": True, "at": now_utc()})

    def built(row: dict) -> None:
        name = row.get("kernel")
        if not isinstance(name, str) or row.get("skipped"):
            return
        rec = dict(read_offered(data_dir) or {})
        rec["names"] = sorted(set(rec.get("names") or []) | {name})
        rec["installed"] = sorted(set(rec.get("installed") or []) | {name})
        rec["failed"] = [n for n in rec.get("failed") or [] if n != name]
        pending = [n for n in rec.pop("pending", None) or [] if n != name]
        if pending:
            rec["pending"] = pending
        if row.get("fallback"):
            rec["fallback"] = {**(rec.get("fallback") or {}), name: row["fallback"]}
        write_offered(data_dir, {**rec, **({"sources_only": True} if sources_only else {}),
                                 "at": now_utc()})
    return built


@contextlib.contextmanager
def _offline():
    """Force the boundary absent through the env opt-out (never set_offline), then put the
    variable back exactly as it was."""
    from rsi_core import mcp
    prev = os.environ.get(mcp.OFFLINE_ENV)
    os.environ[mcp.OFFLINE_ENV] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(mcp.OFFLINE_ENV, None)
        else:
            os.environ[mcp.OFFLINE_ENV] = prev


def _sources_only_row(name: str, arch: str, host_arch: str) -> dict:
    """The report row of a tutorial built with no recording seeded (``sources_only``)."""
    return {"kernel": name, "arch": arch, "host_arch": host_arch, "seeded": [],
            "sources_only": True}


def _bake_kernel(cfg, d: Path, arch: str, sources_only: bool = False) -> dict:
    """Build, seed and tag one tutorial kernel for ``arch``, falling back to its recording's
    arch when inline SASS or ``min_sm`` refuses there -> the kernel's report row.
    ``sources_only``: the same build, fallback included, with nothing seeded."""
    from .inline_sass.errors import arch_supported
    sources_only = sources_only or not is_recorded(d)
    floor, _ = min_sm(d)
    try:
        src = (d / f"{d.name}.cu").read_text(encoding="utf-8")
        low = below_floor(d, arch)
        if low:
            raise TutorialError("arch_too_old", f"{d.name}: {low}", op="min_sm")
        ok, why = arch_supported(arch) if "__sass__(" in src else (True, None)
        if not ok:
            # no inline SASS on this arch at all (sm_75, sm_86)
            raise TutorialError("build_failed", f"{d.name}: {why}", op="inline_sass")
        steps = build_kernel(cfg, d)
        here = not_recorded_here(d, arch)
        # own_recording_only with none here: built and tagged, nothing seeded
        got = (_sources_only_row(d.name, arch, arch) if sources_only else
               {"kernel": d.name, "arch": arch, "host_arch": arch, "seeded": [],
                "not_recorded": here} if here else seed(cfg, d))
    except TutorialError as e:
        # An arch may refuse the inline-SASS step (a block form sm_89 cannot prove, sm_75)
        # or be below min_sm: build for the recording's arch instead and say so. Anything
        # else stops the bake.
        candidates = standin_recordings(d, arch)
        if sources_only and not candidates:
            from rsi_core.arches import ALL_ARCHS
            candidates = [a for a in ALL_ARCHS if arch_supported(a)[0]]
        to = choose_arch(arch, [a for a in candidates if (arch_number(a) or 0) >= floor])
        if e.op not in FALLBACK_OPS or to in (None, arch):
            raise
        kcfg = offline_config(cfg.data_dir, cfg.workdir, to)
        steps = build_kernel(kcfg, d)
        why = str(e).removeprefix(d.name + ": ")
        got = (_sources_only_row(d.name, to, arch) if sources_only else
               seed(kcfg, d, arch=to, host_arch=arch, fallback=why))
        got["fallback"] = {"from": arch, "to": to, "why": why[:500]}
    got["build"] = steps
    info = tag_catalog(cfg, d)
    if info:
        got["tutorial"] = info
    got.update(mark_original(cfg, d.name))
    return got


# how long a build waits for its inline SASS patch's deferred check (redump byte-verify and oracle
# gate) before it reports the check as unfinished
VERIFY_JOIN_S = 120.0


def _joined_working_state(cfg, name: str) -> dict:
    """``name``'s working state once its active patch's deferred check is over. An inline SASS
    apply writes the patched version and then verifies it on daemon threads after its reply, and an
    install runs in a process that exits when it returns, which would kill the check before it
    records the verdict. So the build joins the whole pipeline here, the snapshot included,
    and kicks the check rather than waiting out its idle grace (patch_stack.working_state).
    ``joined`` is False when the check did not finish within VERIFY_JOIN_S."""
    from . import inline_sass_bg
    from .patch_stack import working_state
    ws = working_state(cfg.data_dir, cfg.workdir, name)
    if ws.get("patch"):
        joined = inline_sass_bg.wait_patch_verification(name, ws["patch"], timeout=VERIFY_JOIN_S,
                                                        data_dir=cfg.data_dir)
        ws = dict(working_state(cfg.data_dir, cfg.workdir, name), joined=joined)
    return ws


def _verification_note(cfg, name: str, ws: dict) -> dict:
    """What an install report says of ``name``'s patch check: ``{verification}``, the patch
    record's status, plus ``verification_warning`` when the check did not finish in time, so a
    report never reads as verified while the check is still owed."""
    if not ws.get("patch"):
        return {}
    from .patch_stack import _load_patches
    rec = ((_load_patches(cfg.workdir, name).get("patches") or {}).get(str(ws["patch"])) or {})
    v = rec.get("verification")
    status = (v.get("status") if isinstance(v, dict) else v) or "unknown"
    out = {"verification": status}
    if not ws.get("joined", True):
        out["verification_warning"] = (
            f"the inline SASS check of patch {ws['patch']} did not finish within {VERIFY_JOIN_S:.0f} s, "
            "so its schedule verdict stays pending; build the kernel again to check it")
    return out


def mark_original(cfg, name: str) -> dict:
    """Bookmark the state this build left under ``name`` (and its ``__ref`` twin) as the
    tutorial's shared, protected ``original`` (marks.py), so "Reset to original" is one click.
    That is the working state, patch included: an inline-SASS tutorial's install ends on its
    patch, and the source build under it is a marker that never runs. Doing it again for the
    same build changes nothing, so a resumed install or upgrade never relabels twice.
    Advisory: a mark that cannot be written fails nothing -> ``{original}`` or
    ``{original_error}``."""
    from .marks import set_original
    from .versions import has_artifact
    out = {}
    try:
        for n in (name, twin_name(name)):
            if not has_artifact(cfg.data_dir, n):
                continue
            ws = _joined_working_state(cfg, n)
            if n == name:
                out.update(_verification_note(cfg, n, ws))
            st = ws.get("state")
            if st:
                set_original(cfg.data_dir, n, st)
                if n == name:
                    out["original"] = st
    except Exception as e:                       # noqa: BLE001 — reported, never fatal
        out["original_error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def _build_unrecorded(cfg, d: Path, arch: str) -> dict:
    """A tutorial with no recording yet, for a check bake: built and tagged, nothing
    seeded; below its ``min_sm`` it is skipped with the reason."""
    low = below_floor(d, arch)
    if low:
        return {"kernel": d.name, "recorded": False, "host_arch": arch,
                "skipped": f"{d.name}: {low}"}
    got = {"kernel": d.name, "recorded": False, "arch": arch, "host_arch": arch,
           "build": build_kernel(cfg, d)}
    info = tag_catalog(cfg, d)
    if info:
        got["tutorial"] = info
    got.update(mark_original(cfg, d.name))
    return got


def set_hash(tutorial_dir=None) -> str:
    """The content hash of the shipped tutorial set: every kernel's source, build.json,
    plans and manifests, and the SHIPPED_FILE list. An unrelated release leaves it
    unchanged."""
    h = hashlib.sha256()
    files = []
    for d in installed_kernels(tutorial_dir):
        own = [d / f"{d.name}.cu", d / "build.json", *sorted(d.glob("*.toml")),
               *sorted(d.glob("recorded/*/manifest.json"))]
        files += [(f"{d.name}/{f.relative_to(d)}", f) for f in own]
    # a release that first lists an older version a state holds offers again
    files.append((SHIPPED_FILE, _root(tutorial_dir) / SHIPPED_FILE))
    files.append(("tour.json", _root(tutorial_dir) / "tour.json"))
    for label, f in files:
        if f.is_file():
            h.update(f"{label}\0".encode())
            h.update(sha256_hex(f.read_bytes()).encode())
    return h.hexdigest()


#: how a user asks for a tutorial again, in the words the offer reports
AGAIN = "offer the tutorials again (tutorial_offer {again: true})"
# what not_upgraded says of an install that was cut off after its first write
INTERRUPTED = f"This tutorial's install was interrupted. Delete it, then {AGAIN} to reinstall."


def failed_words(cfg, name: str, e: BaseException, left: Optional[str]) -> str:
    """What the report says of a failed install: what failed, briefly, and what to do
    (``left``: why the name is still in use, or None)."""
    why = str(e).removeprefix(f"{name}: ").strip().splitlines()[0] if str(e).strip() \
        else type(e).__name__
    if len(why) > 300:
        why = why[:297].rstrip() + "..."
    head = f"This tutorial's install failed ({why}). "
    if not left:
        return head + f"{AGAIN[0].upper()}{AGAIN[1:]} to retry."
    from .versions import artifact_claimed
    if artifact_claimed(cfg.data_dir, name):
        # a delete takes the kernel's reference twin along (serve/artifact_ops.py)
        return head + f"Delete it, then {AGAIN} to retry."
    return head + f"What it left stays as it is ({left}): remove that, then {AGAIN} to retry."


def own_leftovers(cfg, d: Path) -> Optional[Dict[str, bytes]]:
    """The files an install of tutorial ``d`` left, {path under the work dir: their bytes},
    when they are all it left and every one is provably its own, else None. All it left: no
    artifact or catalog row of the kernel or its twin, nothing of either in the version store,
    only their work dirs. Provably its own, by path and exact content, never by name alone: a
    file the install's launch_spec step writes, with the bytes that step writes on a scratch
    state, or the kernel's source, <name>.cu or <name>.cu.orig, with the shipped bytes."""
    from .serve.catalog_ops import catalogued
    from .versions import artifact_claimed
    name = d.name
    names = (name, twin_name(name))
    cat = catalogued(cfg.data_dir)
    if any(artifact_claimed(cfg.data_dir, n) or n in cat for n in names):
        return None
    dirs = [n for n in names if os.path.lexists(os.path.join(cfg.workdir, n))]
    if not dirs or store_use(cfg, name):
        return None
    try:
        source = (d / f"{name}.cu").read_text(encoding="utf-8").encode("utf-8")
        own = {f"{name}/{name}{ext}": source for ext in (".cu", ".cu.orig")}
        build = kernel_build(d)
        if build:
            spec = _launch_spec_files(cfg, name, build)
            if spec is None:
                return None
            own.update(spec)
        found = {}
        for n in dirs:
            top = os.path.join(cfg.workdir, n)
            if os.path.islink(top) or not os.path.isdir(top):
                return None
            for root, subdirs, files in os.walk(top):
                if any(os.path.islink(os.path.join(root, x)) for x in subdirs):
                    return None
                for x in files:
                    p = os.path.join(root, x)
                    rel = os.path.relpath(p, cfg.workdir).replace(os.sep, "/")
                    if os.path.islink(p) or not os.path.isfile(p) or rel not in own:
                        return None
                    with open(p, "rb") as f:
                        if f.read() != own[rel]:
                            return None
                    found[rel] = own[rel]
    except (OSError, ValueError, TutorialError):
        return None
    return found


def _launch_spec_files(cfg, name: str, build) -> Optional[Dict[str, bytes]]:
    """{path under the work dir: bytes} of every file the install's launch_spec step writes
    for ``build``, from the same op run on a scratch state."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="kscope-tutorial-") as tmp:
        work = os.path.join(tmp, "work")
        scfg = offline_config(os.path.join(tmp, "data"), work,
                              getattr(cfg, "arch", None) or "sm_90a")
        code, reply = _op("launch_spec")(scfg, {"name": name, "build": build})
        if not (isinstance(reply, dict) and reply.get("ok")):
            return None
        out = {}
        for root, _subdirs, files in os.walk(os.path.join(work, name)):
            for x in files:
                p = os.path.join(root, x)
                with open(p, "rb") as f:
                    out[os.path.relpath(p, work).replace(os.sep, "/")] = f.read()
        return out


def remove_own_leftovers(cfg, files: Dict[str, bytes]) -> bool:
    """Remove ``files`` (own_leftovers'), each moved aside and judged by its bytes again
    first, then the work dirs left empty -> whether all of it went."""
    gone = all([remove_if(cfg.workdir, rel, lambda data, want=want: data == want)
                for rel, want in sorted(files.items())])
    for n in sorted({rel.split("/")[0] for rel in files}, reverse=True):
        sub = sorted({os.path.dirname(rel) for rel in files if rel.startswith(n + "/")},
                     key=len, reverse=True)
        for rel_dir in sub + [n]:
            head, last = os.path.split(rel_dir)
            with contextlib.suppress(OSError):
                from .tutorial_bundle import _dir_fd
                pfd = _dir_fd(cfg.workdir, head)
                try:
                    os.rmdir(last, dir_fd=pfd)             # only an empty one goes
                finally:
                    os.close(pfd)
    return gone


def shipped_versions(tutorial_dir=None) -> dict:
    """``{kernel: {source, plans: {function}, build}}`` from SHIPPED_FILE; raises when
    missing or unreadable."""
    p = _root(tutorial_dir) / SHIPPED_FILE
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise TutorialError("no_shipped_list", f"{p.name} is missing")
    except (OSError, ValueError) as e:
        raise TutorialError("no_shipped_list", f"{p.name} is unreadable ({e})")
    if not (isinstance(doc, dict) and doc.get("schema") == SHIPPED_SCHEMA
            and isinstance(doc.get("kernels"), dict)):
        raise TutorialError("no_shipped_list", f"{p.name} is not a {SHIPPED_SCHEMA} list")
    return doc["kernels"]


def _save_prior(cfg, name: str, entry: dict) -> None:
    """Save what an upgrade replaces as a tutorial directory a rebuild reads, plus
    prior.json (written last), before the rebuild's first write."""
    root = Path(cfg.data_dir, entry["prior"])
    kd = root / name
    try:
        done = read_json(str(root / "prior.json")).get("from") == entry["from"]
    except (OSError, ValueError, AttributeError):
        done = False
    if done and (kd / f"{name}.cu").is_file() and \
            sha256_text((kd / f"{name}.cu").read_bytes()) == entry["from"]:
        return                  # saved whole already (prior.json is written last)
    src = artifact_source(cfg.data_dir, name)[0]
    if not isinstance(src, str) or sha256_hex(src.encode("utf-8")) != entry["from"]:
        raise TutorialError("no_prior", f"{name}: its prior source is gone before it was saved")
    files = {f"{name}.cu": src.encode("utf-8")}
    for p in sorted(Path(cfg.workdir, name, "plans").glob("*.toml")):
        files[p.name] = p.read_bytes()
    if entry.get("build"):
        files["build.json"] = json_bytes(entry["build"])
    for f, b in files.items():
        write_atomic(kd / f, b)
    write_atomic(root / "prior.json", json_bytes(
        {"schema": PRIOR_SCHEMA, "kernel": name, **entry, "restore": restore_hint(name)}))


def _rebuild_prior(data_dir: str, workdir: str, name: str, entry: dict,
                   tutorial_dir=None) -> dict:
    """Build the prior version again under ``name`` for its own arch; tag it."""
    kd = Path(data_dir, entry["prior"], name)
    prior_source_path(data_dir, name, entry)
    cfg = offline_config(data_dir, workdir, entry.get("arch") or "sm_90a")
    # the prior build record exactly: a newer release may have set one it did not have
    set_build_record(cfg, name, entry.get("build"))
    steps = build_kernel(cfg, kd)
    # the restore's process exits next, so its patch's check settles first
    checked = _verification_note(cfg, name, _joined_working_state(cfg, name))
    info = _header(kd, tutorial_dir)
    if info:
        info["of"] = max(info["of"], info["order"], len(tutorial_kernels(tutorial_dir)))
        tag_catalog(cfg, kd, info=info, tutorial_dir=tutorial_dir)
    ident = build_identity(data_dir, workdir, name)
    return {"build": steps, "version_id": ident["version_id"],
            "same_build": ident["version_id"] == entry.get("prior_version_id"), **checked}


def restore(data_dir: str, workdir: str, name: str, *, tutorial_dir=None,
            dry_run: bool = False) -> dict:
    """Put back the version the last upgrade of tutorial ``name`` replaced, rebuilt from
    ``<data>/tutorials_prior/...`` for its own arch; when the rebuild is the same build its
    runs and captures are current again. Refuses when no upgrade replaced it, it is the
    prior version already, or it was edited or deleted since. ``dry_run`` writes nothing
    and says what it would rebuild or refuse (the same checks: ``_restore_plan``)."""
    data_dir, workdir = os.path.abspath(data_dir), os.path.abspath(workdir)
    if dry_run:
        try:
            _rec, entry, redo = _restore_plan(data_dir, workdir, name, tutorial_dir)
        except TutorialError as e:
            return {"ok": True, "dry_run": True, "kernel": name, "would_refuse": e.payload()}
        # from: the source built now (on a redo, the prior one); to: the prior source
        return {"ok": True, "dry_run": True, "kernel": name, "would_restore": {
            "from": entry["from"] if redo else entry["to"], "to": entry["from"],
            "arch": entry.get("arch"),
            "prior_version_id": entry.get("prior_version_id"), "prior": entry["prior"],
            "redo": bool(redo)}}
    rec, entry, _redo = _restore_plan(data_dir, workdir, name, tutorial_dir)
    # marked first: a restore cut off after its recompile is done again
    entry["restoring"] = now_utc()
    write_offered(data_dir, rec)
    with _offline():
        got = _rebuild_prior(data_dir, workdir, name, entry, tutorial_dir)
    entry["restored_at"] = now_utc()
    if isinstance(rec.get("retry_upgrade"), dict):
        rec["retry_upgrade"].pop(name, None)        # the user chose the prior: no retry
    # nor is a cut-off upgrade of it finished later
    if isinstance(rec.get("pending"), list) and name in rec["pending"]:
        rec["pending"] = [n for n in rec["pending"] if n != name]
        if not rec["pending"]:
            rec.pop("pending")
    up = rec.get("upgrading")
    if up == name or (isinstance(up, list) and name in up):
        rest = [n for n in up if n != name] if isinstance(up, list) else []
        if rest:
            rec["upgrading"] = rest
        else:
            rec.pop("upgrading")
    write_offered(data_dir, rec)
    return {"ok": True, "kernel": name, "restored": entry["from"], "replaced": entry["to"],
            "prior_version_id": entry.get("prior_version_id"), **got}


def _restore_plan(data_dir: str, workdir: str, name: str, tutorial_dir):
    """Every check of a restore, read only: ``(record, its last upgrade entry of name,
    whether it redoes a cut-off restore)`` or the refusal. Restore and its dry run share
    it, so they cannot disagree."""
    rec = read_offered(data_dir) or {}
    hist = [e for e in (rec.get("upgraded") or {}).get(name) or [] if isinstance(e, dict)]
    if not hist:
        raise TutorialError("no_prior", f"{name} has no prior version to restore: "
                            "no tutorial offer replaced it")
    entry = hist[-1]
    if not all(isinstance(entry.get(k), str) for k in ("prior", "from", "to")):
        raise TutorialError("no_prior", f"{name}: the record of its upgrade is incomplete")
    try:
        src = artifact_source(data_dir, name)[0]
    except (OSError, ValueError):
        raise TutorialError("not_installed", f"{name} is not installed in this state: "
                            "nothing to restore over")
    cur = sha256_hex(src.encode("utf-8")) if isinstance(src, str) else None
    redo = cur == entry["from"] and entry.get("restoring") and not entry.get("restored_at")
    if cur == entry["from"] and not redo:
        raise TutorialError("no_prior", f"{name} is at its prior version "
                            f"{entry['from'][:12]} already")
    hint = f"rebuild it from {entry['prior']}/{name}/ yourself"
    if cur != entry["to"] and not redo:
        try:
            shipped_now = (shipped_versions(tutorial_dir).get(name) or {}).get("source")
        except TutorialError:
            shipped_now = None
        if isinstance(shipped_now, list) and cur in shipped_now:
            # another shipped version, built since the upgrade, is no edit; anything else is
            why = user_edits(read_config(data_dir, workdir, entry.get("arch") or "sm_90a"), name,
                             artifact_source(data_dir, name)[1],
                             shipped_versions(tutorial_dir).get(name) or {}, [src])
            if why:
                raise TutorialError("edited", f"{name} was edited since the upgrade ({why}): "
                                    "restore refused", hint=hint)
            raise TutorialError("other_version", f"{name} is at shipped version {cur[:12]}, not "
                                f"{entry['to'][:12]}, the one its last upgrade made: restore "
                                "refused", hint=hint)
        raise TutorialError("edited", f"{name} was edited since the upgrade "
                            f"({str(cur)[:12]} is not {entry['to'][:12]}): restore refused",
                            hint=hint)
    try:
        known = shipped_versions(tutorial_dir)
    except TutorialError as e:
        raise TutorialError("edited", f"{name}: {e}, so its edits cannot be told: "
                            "restore refused", hint=hint)
    sources = [src]
    shipped = _root(tutorial_dir) / name / f"{name}.cu"
    if redo and shipped.is_file() and sha256_text(shipped.read_bytes()) == entry["to"]:
        sources.append(shipped.read_text(encoding="utf-8"))    # its twin may be the new one's yet
    why = user_edits(read_config(data_dir, workdir, entry.get("arch") or "sm_90a"), name,
                  artifact_source(data_dir, name)[1], known.get(name) or {}, sources,
                  [entry["to_twin"]] if redo and entry.get("to_twin") else [])
    if why:
        raise TutorialError("edited", f"{name} was edited since the upgrade ({why}): "
                            "restore refused", hint=hint)
    prior_source_path(data_dir, name, entry)        # what _rebuild_prior checks first
    return rec, entry, redo


def offer(data_dir: str, workdir: str, arch: str, *, tutorial_dir=None,
          again: bool = False, dry_run: bool = False, sources_only: bool = False) -> dict:
    """Install into an existing state each shipped tutorial it was never offered and has no
    kernel of that name, as the bake does; upgrade an unedited older shipped version an
    offer installed (the prior stays restorable); re-seed an unedited tutorial whose files
    a restore dropped, or that shows a stand-in or older recording. Once per tutorial set
    (set_hash): a deleted tutorial is not offered again, a user's kernel is never touched,
    and an unreadable catalog or record offers nothing. ``again``: offer every tutorial
    the state lacks. ``dry_run``: write nothing. ``sources_only``: install and upgrade by
    building and tagging only, and never seed, re-seed or repair a recording; the record keeps
    it (``sources_only: true``), so a later offer without it does the same. No GPU, no
    network."""
    with _offline():
        return _Offer(os.path.abspath(data_dir), os.path.abspath(workdir), arch,
                      tutorial_dir, again, dry_run, sources_only).run()


class _Offer:
    """One offer over one state. Its phases, in order: read the state (an unknown one offers
    nothing), repair or re-seed what an earlier offer installed, then, once per tutorial set,
    upgrade or install each shipped tutorial, writing the offered record (``_mark``) before
    each one's first write so a run cut off half-way knows what it was doing.

    The record (``rec``, tutorials_offered.json) carries: ``names`` offered, ``installed``
    by an offer, ``upgraded`` history per name (an entry marked ``done_at`` when its upgrade
    finished, ``failed`` when it failed with the source moved off the prior), ``fallback``
    arches, ``pending`` (every name whose install or upgrade began and has not ended, with
    ``upgrading`` for the upgrades among them), ``attempts`` per set, ``repair_attempts``
    and ``retry_upgrade`` (the failed upgrades the next offer tries again, with their
    ``tries`` this set), all bounded by MAX_ATTEMPTS, and ``sources_only`` when the store
    takes the tutorials without their recordings."""

    def __init__(self, data_dir: str, workdir: str, arch: str, tutorial_dir, again: bool,
                 dry: bool, sources_only: bool = False):
        self.data_dir, self.workdir, self.arch = data_dir, workdir, arch
        self.tutorial_dir, self.again, self.dry = tutorial_dir, again, dry
        self.sources_only = sources_only
        self.digest = set_hash(tutorial_dir)
        self.report = {"schema": "tutorial-offer@1", "set": self.digest, "arch": arch,
                       "installed": [], "repaired": [], "taken": {}, "offered_before": [],
                       "failed": {}, "repair_failed": {},
                       "upgraded": {}, "not_upgraded": {}, "upgrade_failed": {}, "undo_failed": {}}
        if dry:
            self.report.update(dry_run=True, would_install=[], would_upgrade={},
                               would_repair=[])

    def run(self) -> dict:
        report = self.report
        why = self._read_state()
        if why:
            report["refused"] = f"{why}: nothing offered"
            return report
        if self.sources_only:
            report["sources_only"] = True
        else:
            # every repair re-seeds a recording, which a sources-only store never takes
            self._repair(*self._plan_repairs())
        if self._start():
            if self.sources_only and not self.dry and not self.rec.get("sources_only"):
                # nothing to offer, but from now on this store takes no recording
                write_offered(self.data_dir, {**self.rec, "sources_only": True})
            return report
        for d in self.dirs:
            self._offer(d)
            if d.name in self.pending and isinstance(self.known, str) \
                    and self.report["not_upgraded"].get(d.name) not in (None, INTERRUPTED):
                # left only because its edits cannot be told now: its work has not ended
                self.keep_open.add(d.name)
                continue
            # its own work ended (done, failed, or left as it is): no longer pending
            self.open.discard(d.name)
            self.open_upgrading.discard(d.name)
        if not self.dry:
            self._mark(final=True)
            self._retag()
        return report

    def _read_state(self) -> Optional[str]:
        """Load the record, the shipped versions and the tutorials -> why the state is
        unknown (an unreadable catalog or record would be overwritten), or None."""
        data_dir = self.data_dir
        # an unreadable registry would read as every tutorial retired: refuse before any write
        why = registry_unreadable(self.tutorial_dir) or catalog_unreadable(data_dir)
        rec = None
        try:
            rec = read_offered(data_dir)
        except TutorialError as e:
            why = why or str(e)
        if why:
            return why
        self.dirs = installed_kernels(self.tutorial_dir)
        self.cfg = cfg = (read_config(data_dir, self.workdir, self.arch) if self.dry
                          else offline_config(data_dir, self.workdir, self.arch))
        try:
            self.known = shipped_versions(self.tutorial_dir)
        except TutorialError as e:
            self.known = f"{e}: no tutorial is replaced"
        if rec is None:
            # a state seeded before the record existed, holding a shipped tutorial built from
            # its own source: every tutorial was offered then, so a missing one was deleted
            shipped = sorted(d.name for d in self.dirs if built_from_shipped(cfg, d))
            if shipped:
                # Only recorded demos existed before offer records. Newly shipped
                # sources-only tutorials were never offered to such a store.
                rec = {"names": sorted(d.name for d in self.dirs if is_recorded(d)),
                       "installed": shipped}
        self.rec = rec = rec or {}
        # the store's own record decides, so every later offer (the serve's tutorial_offer op,
        # a supervisor's start) keeps a sources-only store so without being told
        self.sources_only = self.sources_only or bool(rec.get("sources_only"))
        self.ours_before = set(rec.get("installed") or [])
        self.upgraded = {k: [e for e in v if isinstance(e, dict)]
                         for k, v in (rec.get("upgraded") or {}).items() if isinstance(v, list)}
        # the upgrade histories an install of a deleted tutorial ended (_close_history)
        closed = rec.get("closed_upgrades")
        self.closed = {k: [c for c in v if isinstance(c, dict)] for k, v in closed.items()
                       if isinstance(v, list)} if isinstance(closed, dict) else {}
        self.priors = {e.get(k) for v in self.upgraded.values() for e in v
                       for k in ("prior_version_id", "prior_ref_version_id") if e.get(k)}
        retry = rec.get("retry_upgrade")
        self.retry_info = {n: dict(v) for n, v in retry.items() if isinstance(v, dict)} \
            if isinstance(retry, dict) else {}
        for d in self.dirs:
            hist = self.upgraded.get(d.name)
            if hist and never_finished(cfg, d, hist[-1]):
                # a record from before done_at holding a failed upgrade: drop the
                # entry, as _upgrade_failed does now, and try the upgrade again
                last = hist.pop()
                if not hist:
                    self.upgraded.pop(d.name)
                self.retry_info.setdefault(d.name, {"from": last.get("from"),
                                                    "build": last.get("build")})
        return None

    def _plan_repairs(self):
        """-> (tutorials to re-seed, {name: the stand-in move}, {name: what to keep}): what
        a restore dropped, or a stand-in recording once the arch's own ships."""
        data_dir, cfg, known, report = self.data_dir, self.cfg, self.known, self.report
        broken, reseed, keep = [], {}, {}
        for d in self.dirs:
            if not (d.name in self.ours_before and taken_reason(cfg, d.name)):
                continue
            sup = standin_shown(cfg, d)
            if sup:
                why = self._reseed_blocked(d, known)
                if why:
                    report.setdefault("not_reseeded", {})[d.name] = (
                        (f"a newer {sup[1]} recording ships, but {why}: it keeps the older one"
                         if sup[0] == sup[1] else
                         f"the {sup[1]} recording ships, but {why}: it keeps the {sup[0]} one"))
                    continue
                reseed[d.name] = {"from": sup[0], "to": sup[1],
                                  **({"newer": True} if sup[0] == sup[1] else {})}
                keep[d.name] = sup[2]
                broken.append(d)
            elif is_ours_unedited(cfg, d) and (seeded_files_missing(data_dir, d.name, self.priors,
                                                          (picked_recording(data_dir, d) or (None, None))[1])
                                    or now_recorded_here(data_dir, d)):
                broken.append(d)
        if broken and self.rec.get("repair_attempts", 0) >= MAX_ATTEMPTS:
            report["repair_skipped"] = f"gave up repairing after {MAX_ATTEMPTS} cut-off repairs"
            broken, reseed, keep = [], {}, {}
        if self.dry:
            report["would_repair"] = [d.name for d in broken if d.name not in reseed]
            report["would_reseed"] = reseed
            broken = []
        return broken, reseed, keep

    def _reseed_blocked(self, d: Path, known) -> Optional[str]:
        """Why a tutorial showing a stand-in recording keeps it (edited, or its edits cannot
        be told), or None."""
        if not is_ours_unedited(self.cfg, d):
            return "its source is edited"
        if isinstance(known, str):
            return known.rsplit(": no tutorial is replaced", 1)[0] + ", so its edits cannot be told"
        try:
            src, files, _art = artifact_source(self.data_dir, d.name)
            return user_edits(self.cfg, d.name, files, known.get(d.name) or {}, [src])
        except (OSError, ValueError) as e:
            return f"its artifact is unreadable ({e})"

    def _repair(self, broken: List[Path], reseed: dict, keep: dict) -> None:
        """Re-seed each broken tutorial; ``repair_attempts`` counts runs cut off before the
        end."""
        if not broken:
            return
        from .versions import read_artifact
        data_dir, rec, report = self.data_dir, self.rec, self.report
        write_offered(self.data_dir, {**rec, "repair_attempts": rec.get("repair_attempts", 0) + 1})
        for d in broken:
            try:
                art = read_artifact(data_dir, d.name)
                fb = (rec.get("fallback") or {}).get(d.name) or {}
                kcfg = offline_config(data_dir, self.workdir, art.get("arch") or self.arch)
                to = reseed.get(d.name)
                seed(kcfg, d, arch=to["to"] if to else fb.get("to"),
                     host_arch=fb.get("from"), fallback=fb.get("why"))
                if to:
                    drop_standin_rows(kcfg, d.name, keep[d.name])
                    report.setdefault("reseeded", {})[d.name] = to
                else:
                    report["repaired"].append(d.name)
            except Exception as e:                       # noqa: BLE001 — reported
                report["repair_failed"][d.name] = f"{type(e).__name__}: {e}"[:500]
        self.rec = rec = {**rec, "repair_attempts": 0}       # it ran to the end
        write_offered(self.data_dir, rec)

    def _start(self) -> bool:
        """Begin this set's offer -> True when there is nothing to do (offered already, or
        given up after MAX_ATTEMPTS cut-off offers)."""
        rec, digest = self.rec, self.digest
        # a cut-off upgrade that `restore` undid since has ended: the user chose (a record
        # older code wrote may still name it)
        self.pending = pending = {
            n for n in rec.get("pending") or [] if isinstance(n, str)
            and not (self.upgraded.get(n) or [{}])[-1].get("restored_at")}
        # the cut-off upgrades among them: older code wrote one name, this code a list
        up = rec.get("upgrading")
        self.cut_upgrading = {up} if isinstance(up, str) else \
            {n for n in up if isinstance(n, str)} if isinstance(up, list) else set()
        # every name whose work has not ended, a cut-off one until a later run ends it
        # (one name only lost the first of two cut-off runs)
        self.open, self.open_upgrading = set(pending), self.cut_upgrading & pending
        self.keep_open = set()
        self.failed_before = set(rec.get("failed") or [])
        self.attempts = attempts = dict(rec.get("attempts") or {})
        self.retry_next = {}
        shipped = {d.name for d in self.dirs}
        # a failed upgrade is tried again by the next offers of the same set, MAX_ATTEMPTS
        # times in all
        retry = [n for n, v in sorted(self.retry_info.items())
                 if n in shipped and retry_tries(v, digest) < MAX_ATTEMPTS]
        spent = [n for n, v in sorted(self.retry_info.items())
                 if n in shipped and retry_tries(v, digest) >= MAX_ATTEMPTS]
        self.spent = set() if self.again else set(spent)
        done = rec.get("set") == digest and not pending and not retry
        if not self.again and (done or attempts.get(digest, 0) >= MAX_ATTEMPTS):
            self.report["skipped"] = (
                "this tutorial set was offered already" if done else
                f"gave up on this tutorial set after {MAX_ATTEMPTS} cut-off offers")
            if done and spent:
                self.report["skipped"] += (
                    f"; gave up retrying the failed upgrade of {', '.join(spent)} after "
                    f"{MAX_ATTEMPTS} tries (again: true tries once more, and also offers "
                    "every tutorial this state lacks)")
            return True
        # a run only to retry failed upgrades (the set was offered already) leaves a failed
        # install for the next set, as before
        # (a first offer of a set records it only at its end, so a resumed run of a set
        # recorded already is a retry run too)
        retry_only = rec.get("set") == digest
        self.before = (set() if self.again
                       else (set(rec.get("names") or []) | self.failed_before) - pending
                       if retry_only else
                       set(rec.get("names") or []) - pending - self.failed_before)
        self.names, self.installed = set(self.before) - self.failed_before, set(self.ours_before)
        self.fallbacks = dict(rec.get("fallback") or {})
        self.retried = set()
        attempts[digest] = attempts.get(digest, 0) + 1
        if self.open and not self.dry:
            # resuming a cut-off run counts now, even if this one stops before its first write
            write_offered(self.data_dir, {**rec, "attempts": attempts})
        return False

    def _mark(self, pend: Optional[str] = None, upgrading: bool = False,
              final: bool = False) -> None:
        # written before a tutorial's first write, so a state stopped half-way knows the name
        # is its own unfinished install or upgrade, along with every earlier one whose work
        # has not ended yet; the old set stays until the end (``final``)
        if pend is not None:
            self.open.add(pend)
            if upgrading:
                self.open_upgrading.add(pend)
        if final:
            # what is still open stays pending, so the next start (MAX_ATTEMPTS) tries again
            self.open &= self.keep_open
            self.open_upgrading &= self.keep_open
        rec = self.rec
        # mid-way, the retries still to do stay recorded as they were; at the end, this
        # offer's failures and, counted as a try, every retry it did not settle
        retry = {**(self._carried() if final else self.retry_info), **self.retry_next}
        write_offered(self.data_dir, {
            "set": self.digest if final else rec.get("set"),
            "names": sorted(self.names), "installed": sorted(self.installed),
            "failed": sorted((self.failed_before - self.retried) | set(self.report["failed"])),
            **({"fallback": self.fallbacks} if self.fallbacks else {}),
            **({"upgraded": self.upgraded} if self.upgraded else {}),
            **({"closed_upgrades": self.closed} if self.closed else {}),
            **({"repair_attempts": rec["repair_attempts"]} if rec.get("repair_attempts") else {}),
            **({"retry_upgrade": retry} if retry else {}),
            **({"pending": sorted(self.open), "attempts": self.attempts} if self.open else {}),
            **({"upgrading": sorted(self.open_upgrading & self.open)}
               if self.open_upgrading & self.open else {}),
            **({"sources_only": True} if self.sources_only else {}),
            "at": now_utc()})

    def _spent_why(self, name: str) -> str:
        info = self.retry_info.get(name) or {}
        return (f"its upgrade failed in {MAX_ATTEMPTS} offers of this tutorial set "
                f"({str(info.get('why') or 'see the earlier reports')[:300]}): left as it is; "
                "again: true tries once more (and also offers every tutorial this state lacks)")

    def _carried(self) -> dict:
        """The retries this offer neither finished nor failed again (refused for now, say a
        snapshot missing), each counted as a try of this set, so a later offer still tries
        them and MAX_ATTEMPTS still bounds them. One that needs nothing any more (the
        shipped source built whole) goes."""
        out = {}
        dirs = {d.name: d for d in self.dirs}
        for n, v in self.retry_info.items():
            d = dirs.get(n)
            if d is None:
                continue
            last = (self.upgraded.get(n) or [{}])[-1]
            try:
                done = artifact_source_sha(self.data_dir, n) == \
                    sha256_text((d / f"{n}.cu").read_bytes()) and not last.get("failed")
            except (OSError, ValueError):
                done = False
            if not done:
                out[n] = {**v, "set": self.digest, "tries": retry_tries(v, self.digest) + 1}
        return out

    def _offer(self, d: Path) -> None:
        """One shipped tutorial: upgrade it, finish a cut-off upgrade, leave it (offered
        before, an upgrade history, a taken name) or install it."""
        from .versions import artifact_claimed
        data_dir, rec, report, name = self.data_dir, self.rec, self.report, d.name
        chk = upgrade_check(self.cfg, d, rec, self.known, self.pending)
        if chk is not None:
            info, why = chk
            self.names.add(name)
            if why or name in self.spent:
                report["not_upgraded"][name] = why or self._spent_why(name)
            elif self.dry:
                report["would_upgrade"][name] = {"from": info["from"], "to": info["to"]}
            else:
                self._upgrade(d, info)
            return
        if self._finish_cut_upgrade(d):
            return
        if name in self.before:
            report["offered_before"].append(name)
            return
        history = self.upgraded.get(name) or name in self.cut_upgrading or \
            os.path.lexists(os.path.join(data_dir, PRIOR_DIR, name))
        reinstall = False
        if history and (name in self.pending or not name_unused(self.cfg, name)):
            # An upgrade history never takes the install path but this one: `again` installs
            # a tutorial the user deleted whole, its kernel, its twin and both work dirs gone
            # and none of its work open. The install path's plan op once rewrote a plan the
            # user had edited, under a record left `pending` by a cut-off upgrade; a deleted
            # kernel keeps no plan, and a pending name still waits here.
            reinstall = self.again and name not in self.pending \
                and name not in self.cut_upgrading and not name_unused(self.cfg, name)
        if history and not reinstall and (name in self.pending
                                          or not name_unused(self.cfg, name)):
            self.names.add(name)
            report["not_upgraded"][name] = (
                "it has an upgrade history and is no upgrade this offer can finish ("
                + ("its kernel is gone: deleted" if not artifact_claimed(data_dir, name) else
                   f"its source {str(artifact_source_sha(data_dir, name))[:12]} is neither side of it")
                + "): left as it is")
            return
        if name in self.pending and name_unused(self.cfg, name):
            # A cut-off install is redone only from nothing, or from leftovers provably its
            # own (own_leftovers). Otherwise the user may have changed or added anything there
            # since (a source, a plan, a build setting, a SASS undo, a file), and nothing tells
            # that from the install's own writes, so what it left is the user's.
            own = own_leftovers(self.cfg, d)
            if own is None:
                self.names.add(name)
                report["not_upgraded"][name] = INTERRUPTED
                return
            if self.dry:
                report["would_install"].append(name)
                return
            if not remove_own_leftovers(self.cfg, own) or name_unused(self.cfg, name):
                self.names.add(name)
                report["not_upgraded"][name] = INTERRUPTED
                return
        why = name_unused(self.cfg, name)
        if why:
            report["taken"][name] = why
            self.names.add(name)
            return
        if self.dry:
            report["would_install"].append(name)
            if reinstall:
                report.setdefault("would_close_history", []).append(name)
            return
        if reinstall:
            why = self._close_history(name)
            if why:
                self.names.add(name)
                report["not_upgraded"][name] = f"{why}: left as it is"
                return
        self._install(d)

    def _close_history(self, name: str) -> Optional[str]:
        """End deleted tutorial ``name``'s upgrade history before installing it again -> why
        it cannot, or None. Its prior snapshots move aside first, to
        ``tutorials_prior/<name>.closed-<time>``, so a later upgrade saves its own; then the
        entries move to ``closed_upgrades``, which the install's first record write (_mark)
        keeps. Restore then has no prior to rebuild over the new kernel."""
        src = os.path.join(self.data_dir, PRIOR_DIR, name)
        moved = None
        if os.path.lexists(src):
            stamp = now_utc().replace(":", "")
            moved = f"{name}.closed-{stamp}"
            n = 1
            while os.path.lexists(os.path.join(self.data_dir, PRIOR_DIR, moved)):
                n += 1
                moved = f"{name}.closed-{stamp}-{n}"
            try:
                # a copy and a removal where a rename cannot (a directory in an overlay's
                # lower layer, as an image's is)
                import shutil
                shutil.move(src, os.path.join(self.data_dir, PRIOR_DIR, moved))
            except OSError as e:
                return f"its prior snapshots could not be moved aside ({e})"
        self.closed.setdefault(name, []).append(
            {"at": now_utc(), "entries": self.upgraded.pop(name, []),
             **({"prior_dir": f"{PRIOR_DIR}/{moved}"} if moved else {})})
        self.retry_info.pop(name, None)
        # not installed until this install ends, as a first install: a cut-off one is then an
        # interrupted install, never an upgrade of what it left
        self.installed.discard(name)
        self.report.setdefault("history_closed", []).append(name)
        return None

    def _finish_cut_upgrade(self, d: Path) -> bool:
        """An upgrade cut off part-way -> True when this handled the tutorial (the user
        deleted it, or its recompile finished and the upgrade completes)."""
        from .versions import artifact_claimed
        data_dir, rec, report, name = self.data_dir, self.rec, self.report, d.name
        last = (self.upgraded.get(name) or [None])[-1]
        # a failed upgrade that moved the source is finished the same way, by a later offer
        failed = bool(last and last.get("failed") and not last.get("restoring"))
        cut_upgrade = (name in self.pending or failed) and last and not last.get("restored_at") and (
            name in self.cut_upgrading
            or artifact_source_sha(data_dir, name) in (last.get("from"), last.get("to")))
        if cut_upgrade and name in self.cut_upgrading and not artifact_claimed(data_dir, name):
            # an upgrade never removes the artifact: the user deleted it
            self.names.add(name)
            report["offered_before"].append(name)
            return True
        if not (cut_upgrade and artifact_source_sha(data_dir, name) == last.get("to")):
            return False
        # an upgrade cut off after its recompile finishes as an upgrade, never an install
        # (whose failure removes the name, the user's runs with it)
        self.names.add(name)
        why = redo_blocked(self.cfg, d, self.known, last) or \
            (self._spent_why(name) if name in self.spent else None)
        if why:
            report["not_upgraded"][name] = why
        elif self.dry:
            report["would_upgrade"][name] = {"from": last.get("from"), "to": last.get("to")}
        else:
            new_src = (d / f"{name}.cu").read_text(encoding="utf-8")
            self._upgrade(d, {**{k: v for k, v in last.items()
                                 if k not in ("prior", "at", "restoring", "failed", "done_at")},
                              "to": sha256_hex(new_src.encode("utf-8")),
                              "to_twin": twin_source_sha(new_src, name)})
        return True

    def _install(self, d: Path) -> None:
        name = d.name
        self._mark(name)
        self.retried.add(name)
        try:
            self._built(name, _bake_kernel(self.cfg, d, self.arch,
                                           sources_only=self.sources_only))
            self.report["installed"].append(name)
            self.names.add(name)
        except Exception as e:                       # noqa: BLE001 — recorded, not retried
            # What a failed install wrote stays, but for leftovers provably its own: removing
            # the rest could take what the user changed meanwhile. What stays keeps the name
            # in use, so no later install builds over it, and it is no installed tutorial, so
            # no upgrade does either.
            self.installed.discard(name)
            own = own_leftovers(self.cfg, d)
            if own is not None:
                remove_own_leftovers(self.cfg, own)
            self.report["failed"][name] = failed_words(self.cfg, name, e,
                                                       name_unused(self.cfg, name))
            self.report.setdefault("failed_errors", {})[name] = f"{type(e).__name__}: {e}"[:2000]

    def _built(self, name: str, got) -> None:
        """``name`` is installed now, built for the recording's arch when the bake fell back."""
        if isinstance(got, dict) and got.get("fallback"):
            self.fallbacks[name] = got["fallback"]
        else:
            self.fallbacks.pop(name, None)            # built for its own arch now
        self.installed.add(name)

    def _upgrade(self, d: Path, info: dict) -> None:
        """Replace tutorial ``d``: record and save the prior version first, then build and
        seed the shipped one under the same name. The prior build stays in the version
        store; a failure rebuilds it."""
        cfg, upgraded, report, name = self.cfg, self.upgraded, self.report, d.name
        entry = {**info, "prior": f"{PRIOR_DIR}/{name}/{info['from'][:12]}", "at": now_utc()}
        same = [e for e in upgraded.get(name) or []
                if e.get("from") == entry["from"] and e.get("to") == entry["to"]
                and not e.get("restored_at") and not e.get("done_at")]
        prev = self.retry_info.get(name) or {}
        if same:
            # a resumed upgrade: what the first attempt recorded about the prior is the truth
            entry = {**entry, **{k: v for k, v in same[-1].items()
                                 if k in ("prior_version_id", "prior_ref_version_id", "arch",
                                          "build")}}
            if "build" not in same[-1]:
                entry.pop("build", None)
        elif prev.get("from") == entry["from"] and "build" in prev:
            # a failed upgrade tried again: the prior's build record as that attempt saw it,
            # even when it could not be put back after
            entry.pop("build", None)
            if prev["build"]:
                entry["build"] = prev["build"]
        hist = [e for e in upgraded.get(name) or []
                if not (e.get("from") == entry["from"] and e.get("to") == entry["to"])]
        upgraded[name] = hist + [entry]                  # a cut-off upgrade redone: one entry
        self._mark(name, upgrading=True)
        try:
            _save_prior(cfg, name, entry)
            got = _bake_kernel(cfg, d, self.arch, sources_only=self.sources_only)
        except Exception as e:                           # noqa: BLE001 — reported
            self._upgrade_failed(d, entry, hist, f"{type(e).__name__}: {e}"[:400])
            return
        # finished: only now may its prior showing again mean the user put it back
        entry["done_at"] = now_utc()
        self.retry_info.pop(name, None)
        self._built(name, got)
        report["upgraded"][name] = {"from": entry["from"], "to": entry["to"],
                                    "prior_version_id": entry["prior_version_id"],
                                    "prior": entry["prior"], "restore": restore_hint(name)}

    def _upgrade_failed(self, d: Path, entry: dict, hist: list, why: str) -> None:
        """Put the prior version back (rebuilt, or its build record restored). If the artifact
        is at the prior source after that, nothing was replaced, so the entry goes whatever
        else failed (a kept entry reads as the user putting the prior back) and a
        failed undo is reported on its own. If it is not, the entry stays for ``restore``,
        marked ``failed``. Either way a later offer tries the upgrade again
        (``retry_upgrade``)."""
        cfg, name, report = self.cfg, d.name, self.report
        moved = artifact_source_sha(cfg.data_dir, name) != entry["from"]
        undo = None
        try:
            if moved:
                _rebuild_prior(cfg.data_dir, cfg.workdir, name, entry, d.parent)
            else:
                set_build_record(cfg, name, entry.get("build"))
        except Exception as e2:                          # noqa: BLE001 — reported
            undo = f"{type(e2).__name__}: {e2}"[:400]
        prev = self.retry_info.get(name) or {}
        tries = retry_tries(prev, self.digest) if prev.get("from") == entry["from"] else 0
        self.retry_next[name] = {"set": self.digest, "from": entry["from"], "tries": tries + 1,
                                 "build": entry.get("build"), "why": why[:300]}
        if artifact_source_sha(cfg.data_dir, name) == entry["from"]:
            self.upgraded[name] = hist                   # nothing replaced
            if not hist:
                self.upgraded.pop(name)
            report["upgrade_failed"][name] = f"{why}; it is left at {entry['from'][:12]}"
            if undo:
                report["undo_failed"][name] = (
                    "its prior version was recompiled from its source, but the rebuild then "
                    f"failed ({undo})" if moved else
                    f"its build record could not be put back ({undo})")
            return
        entry["failed"] = (why + (f"; the prior version could not be rebuilt ({undo})"
                                  if undo else ""))[:600]
        report["upgrade_failed"][name] = (
            f"{why}; the prior version could not be rebuilt "
            f"({undo or 'its source is not the prior one'})"[:600]
            + f"; restore it with {restore_hint(name)}")

    def _retag(self) -> None:
        """The set changed: retag every unedited tutorial an offer installed with its
        count, and untag every name the registry no longer holds (untag_retired). A failed
        repair keeps its not_recorded badge, so the next offer retries."""
        for d in self.dirs:
            retry = d.name in self.report["repair_failed"] and now_recorded_here(self.data_dir, d)
            if (_header(d, self.tutorial_dir) is None or
                    d.name in self.installed and built_from_shipped(self.cfg, d) and not retry):
                try:
                    tag_catalog(self.cfg, d)
                except Exception as e:                   # noqa: BLE001 - advisory: the label only
                    self.report.setdefault("retag_failed", {})[d.name] = \
                        f"{type(e).__name__}: {e}"[:200]
        # a tutorial renamed or removed from the registry has no directory left to visit
        try:
            gone = untag_retired(self.cfg, self.tutorial_dir)
        except Exception as e:                           # noqa: BLE001 - advisory: the label only
            self.report.setdefault("retag_failed", {})["(retired)"] = \
                f"{type(e).__name__}: {e}"[:200]
        else:
            if gone:
                self.report["untagged"] = gone


def _kernel_dir(arg: str, tutorial_dir) -> Path:
    return Path(arg) if Path(arg).is_dir() else _root(tutorial_dir) / arg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lineinfo_split.tutorial",
                                 description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="write recorded/<arch>/ from a recording's "
                                      "data dir and workdir")
    r.add_argument("--kernel", required=True, help="tutorial kernel name or directory")
    r.add_argument("--data", required=True, help="the recording serve's --data dir")
    r.add_argument("--work", required=True, help="the recording serve's --workdir")
    r.add_argument("--function", action="append",
                   help="a function to ship (repeat; default: every <function>.toml)")
    r.add_argument("--arch", help="refuse unless the recording is built for this arch")
    r.add_argument("--require", action="append",
                   help="a kind that must be there: all, KIND or FUNCTION:KIND (repeat)")
    s = sub.add_parser("seed", help="seed one kernel's recording into a built data dir")
    s.add_argument("--kernel", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--arch", required=True, help="the host's build arch")
    s.add_argument("--recording", help="the recorded arch to load (default: nearest)")
    b = sub.add_parser("bake", help="build + seed every recorded tutorial kernel "
                                    "into <out>/data and <out>/work (no GPU, no network)")
    b.add_argument("--out", required=True)
    b.add_argument("--arch", required=True, help="the arch to build for, e.g. sm_103a")
    b.add_argument("--kernel", action="append", help="only these kernels (repeat)")
    b.add_argument("--unrecorded", action="store_true",
                   help="also build the tutorials with no recording yet (built and tagged, "
                        "nothing seeded): a build check, never an image")
    b.add_argument("--sources-only", action="store_true",
                   help="build and tag every tutorial and seed no recording; a whole bake "
                        "records the store as sources-only, so no later offer seeds one")
    o = sub.add_parser("offer", help="install into an existing state each tutorial it "
                                     "was never offered (once per tutorial set; no GPU)")
    o.add_argument("--data", required=True)
    o.add_argument("--work", required=True)
    o.add_argument("--arch", required=True, help="the arch to build for, e.g. sm_90a")
    o.add_argument("--again", action="store_true",
                   help="offer every tutorial the state lacks, even one offered before")
    o.add_argument("--dry-run", action="store_true",
                   help="write nothing; say what it would install, replace and repair")
    o.add_argument("--sources-only", action="store_true",
                   help="build and tag only, never seed a recording; the store keeps it, so "
                        "later offers do the same")
    u = sub.add_parser("restore", help="put back the version an offer's upgrade of a "
                                       "tutorial replaced (no GPU)")
    u.add_argument("--data", required=True)
    u.add_argument("--work", required=True)
    u.add_argument("--kernel", required=True, help="the tutorial's name, e.g. crash_hang_debug")
    u.add_argument("--dry-run", action="store_true",
                   help="write nothing; say what it would restore, or why it would refuse")
    sub.add_parser("offered", help="print a state's offered record as JSON (null when it has "
                                   "none)").add_argument("--data", required=True)
    for p in (r, s, b, o, u):
        p.add_argument("--tutorial-dir", help="default: demos/tutorial beside the package")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record":
            m = record(a.data, a.work, _kernel_dir(a.kernel, a.tutorial_dir),
                       functions=a.function, arch=a.arch,
                       require=parse_require(a.require))
            out = {"ok": True, "kernel": m["kernel"], "arch": m["arch"],
                   "archive_bytes": m["archive"]["bytes"],
                   "captures": [f"{c['function']}/{c['kind']}" for c in m["captures"]]}
        elif a.cmd == "seed":
            from .launch.context import PlanContext
            cfg = PlanContext(workdir=a.work, data_dir=a.data, arch=a.arch, gpu_type=None,
                              sources={}, cubins={}, actor=SEED_ACTOR)
            out = seed(cfg, _kernel_dir(a.kernel, a.tutorial_dir), arch=a.recording)
        elif a.cmd == "offer":
            out = offer(a.data, a.work, a.arch, tutorial_dir=a.tutorial_dir, again=a.again,
                        dry_run=a.dry_run, sources_only=a.sources_only)
        elif a.cmd == "restore":
            out = restore(a.data, a.work, a.kernel, tutorial_dir=a.tutorial_dir,
                          dry_run=a.dry_run)
        elif a.cmd == "offered":
            out = read_offered(a.data)
        else:
            out = bake(a.out, a.arch, tutorial_dir=a.tutorial_dir, kernels=a.kernel,
                       unrecorded=a.unrecorded, sources_only=a.sources_only)
    except TutorialError as e:
        print(json.dumps(e.payload()), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
