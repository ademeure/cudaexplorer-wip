"""How each check of a cubin's exact bytes ended: the record the serve's run gate reads.

A SASS patch, a text edit, a reschedule or a CompileIQ winner makes a cubin from another cubin, and
the serve runs such bytes on a GPU, or stages them where a run can name them, only once a check has
passed on them (proof before use, serve/patches.py). Each check that ends leaves one
``verification`` item: the bytes' sha256 and the outcome, with the patch, the version, the writer
and the time for audit. An apply that checked its bytes before it persisted them (a text edit's
oracle gate, a reschedule's decode-back gate, CompileIQ's validation, an inline SASS patch verified
inline) records its pass as it records the patch. The items are append-only and belong to the
kernel, not to a version, so thinning a version keeps them, and a pack never carries them
(items/pack.py:_SKIP_KINDS), so an import cannot vouch for any bytes.

The rule (:func:`judge`): over every settled outcome that counts for the exact bytes, a failure
refuses them, and a pass with no failure runs them. A check this store ran counts in every kernel,
whichever patch or kernel made the same bytes. An outcome the backfill recorded (below) counts only
in its own kernel, because it came from what the store held, which a pack may have brought. A check
that never returned settles nothing: one that a newer patch overtook (superseded), and one that
crashed, timed out or whose tool or operation was killed (interrupted). Nor does the absence of any
check: the gate then joins a check of those bytes still running in its process, or refuses and asks
for the patch to be applied again. Only a check that ran and found the bytes wrong is a failure,
which no later pass undoes. No order between outcomes counts, so neither a clock, the order of two
applies, nor which records a rebuild retired can turn a verdict around.

A store made before these items held its verdicts on the patch records and on the versions the
patches froze. :func:`backfill` records those once per data dir, when a serve opens it, and
:func:`backfill_report` says how many derived versions it left with none.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Optional

from rsi_core import forksafe
from rsi_core.io import atomic_write_json, locked

from . import items
from .stamps import utc_stamp

KIND = "verification"
PASSED, FAILED = "passed", "failed"
# how a check that never returned ended: no verdict on the bytes, kept for audit
SUPERSEDED, INTERRUPTED = "superseded", "interrupted"
OUTCOMES = (PASSED, FAILED, SUPERSEDED, INTERRUPTED)
# judge's state when no recorded outcome settles the bytes
UNSETTLED = "unsettled"
#: how every producer the backfill records starts: such an outcome counts in its own kernel only
BACKFILLED = "backfill"
#: how a pass starts that a new person's serve recorded from the starting kernels' bake (serve/starting_bake.py:
#: the release's own check of the release's own kernels, for exactly the cubins the bake's pack laid), which counts
#: in its own kernel only, as a backfilled one does
STARTING = "starting-bake"

# (data dir, sha256) of each failure this process could not record: its bytes stay refused here
# until the process ends, so a store that refused the write cannot let an older pass run them
_UNRECORDED_FAILURES: set = set()
_UNRECORDED_LOCK = forksafe.fresh(threading.Lock())


def is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def cubin_sha256(desc) -> Optional[str]:
    """The sha256 of version descriptor ``desc``'s cubin, or None when it names none (a malformed
    descriptor among them)."""
    hashes = desc.get("hashes") if isinstance(desc, dict) else None
    sha = hashes.get("cubin_sha256") if isinstance(hashes, dict) else None
    return sha.lower() if is_sha256(sha) else None


def record(data_dir: str, kernel: str, sha256: str, outcome: str, *, producer: str,
           patch_id=None, version_id: Optional[str] = None, reason: Optional[str] = None) -> dict:
    """Record that one check of the bytes whose sha256 is ``sha256`` ended in ``outcome`` -> the
    item's document. ``producer`` names the writer, for audit.

    Every failure to write raises, because the caller must say so: an outcome that is not recorded
    leaves the bytes without it. A failure that could not be recorded still refuses its bytes in
    this process (:func:`judge`)."""
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown verification outcome {outcome!r}")
    if not is_sha256(sha256):
        raise ValueError(f"a verification names a cubin by its sha256, not {sha256!r}")
    sha = sha256.lower()
    meta = {"cubin_sha256": sha, "outcome": outcome, "producer": producer, "patch_id": patch_id,
            "version_id": version_id, "time": utc_stamp(), **({"reason": reason} if reason else {})}
    try:
        # the id leads with the sha256, so the outcomes of some bytes are one range of the index
        return items.publish(data_dir, KIND, f"{sha}.{uuid.uuid4().hex[:24]}", meta, kernel=kernel)
    except BaseException:
        if outcome == FAILED:
            with _UNRECORDED_LOCK:
                _UNRECORDED_FAILURES.add((os.path.abspath(data_dir), sha))
        raise


def outcome_of(rec: dict) -> Optional[str]:
    """The settled outcome a patch record holds, read as the run gate read records before these
    items existed: a check still pending, superseded or interrupted settles nothing (whatever
    ``invalidated`` says of an interrupted one, and an older serve's failure of a check that never
    judged the bytes is an interrupted one: never_judged), ``invalidated`` or "failed" is a
    failure, and "passed", or no ``verification`` at all (a check that ran before the record was
    made), is a pass. None for anything else."""
    state = rec.get("verification")
    if state in ("pending", SUPERSEDED, INTERRUPTED) or never_judged(rec):
        return None
    if rec.get("invalidated") or state == FAILED:
        return FAILED
    return PASSED if state in (None, "", PASSED) else None


#: words that plainly say a check never judged its bytes, in the reason an older serve recorded
#: for it as a failure: the apply stopped waiting for it or it returned nothing (the inline SASS
#: tail), the oracle gate could not run (kerneltools), nvdisasm was missing, could not start, timed
#: out or was cancelled (rsi_core.nvdisasm), or the system refused it (an OS error's number)
_NO_VERDICT_WORDS = (
    "did not return a verdict before the apply finished waiting for it",
    "verification returned no verdict", "can never return a verdict", "oracle gate failed to run",
    "nvdisasm not found", "the nvdisasm binary was replaced", "ran past its",
    "no nvdisasm slot freed before the deadline", "cancelled while waiting for an nvdisasm slot",
    "cancelled before it ran", "cancelled: killed", "cancelled while another call disassembled",
    "cannot establish the nvdisasm concurrency limit", "cannot hash nvdisasm binary",
    "kept changing while it was hashed", "oracle gate failed: cannot run ",
    "cannot open nvdisasm input", "nvdisasm input changed while", "[Errno ",
)
#: a check that crashed, as the inline SASS tail recorded one: the exception's class name leads
#: its words, where a check that ran and found the bytes wrong gave words of its own
_CRASHED = re.compile(r"background verification failed: \w*"
                      r"(?:\wError|Exception|Timeout|Expired|Cancelled|Unavailable): ")


def never_judged(rec: dict) -> bool:
    """Whether patch record ``rec`` says its check failed in words that plainly say the check never
    judged the bytes, as a serve before the reported case recorded a check that crashed, timed out or could
    not run its tool. Such a record is read as interrupted: it settles nothing."""
    reason = rec.get("invalidated_reason")
    return (bool(rec.get("invalidated") or rec.get("verification") == FAILED)
            and isinstance(reason, str)
            and (any(words in reason for words in _NO_VERDICT_WORDS)
                 or _CRASHED.match(reason) is not None))


@dataclass(frozen=True)
class Judgement:
    """What :func:`judge` found: ``state`` is PASSED, FAILED or UNSETTLED, and ``failed`` and
    ``passed`` hold the item documents of those outcomes, oldest first."""
    state: str
    failed: tuple = ()
    passed: tuple = ()


def outcomes(data_dir: str, sha256: str) -> list:
    """The documents of every outcome recorded for these bytes, in any kernel, oldest first."""
    if not is_sha256(sha256):
        return []
    sha = sha256.lower()
    with items.reading(data_dir) as db:
        # every id of these bytes sorts between "<sha>." and "<sha>/", the next character
        rows = db.execute("SELECT document FROM pubs WHERE kind=? AND iid>=? AND iid<? "
                          "ORDER BY published_ns,iid", (KIND, sha + ".", sha + "/")).fetchall()
    return [json.loads(raw) for (raw,) in rows]


def judge(data_dir: str, sha256: str, kernel: Optional[str]) -> Judgement:
    """The rule over every outcome recorded for these bytes that counts for ``kernel``, the kernel
    whose patch or version holds them: any failure refuses (FAILED), a pass with no failure runs
    (PASSED), and anything else, an unchecked cubin among it, is UNSETTLED."""
    return _rule(data_dir, sha256, kernel, outcomes(data_dir, sha256))


def _rule(data_dir: str, sha256: str, kernel: Optional[str], docs: list) -> Judgement:
    """:func:`judge` over ``docs``, the outcomes recorded for these bytes, oldest first."""
    docs = [d for d in docs if _counts_for(d, kernel)]
    failed = tuple(d for d in docs if d["meta"].get("outcome") == FAILED)
    passed = tuple(d for d in docs if d["meta"].get("outcome") == PASSED)
    if not failed and is_sha256(sha256):
        with _UNRECORDED_LOCK:
            lost = (os.path.abspath(data_dir), sha256.lower()) in _UNRECORDED_FAILURES
        if lost:
            failed = ({"kernel": None, "meta": {
                "cubin_sha256": sha256.lower(), "outcome": FAILED, "patch_id": None,
                "reason": "a check of these bytes failed in this serve, and the store could not "
                          "record it"}},)
    state = FAILED if failed else PASSED if passed else UNSETTLED
    return Judgement(state, failed, passed)


def _counts_for(doc: dict, kernel: Optional[str]) -> bool:
    """Whether outcome ``doc`` counts for ``kernel``'s bytes: a check this store ran counts for
    every kernel, and an outcome the backfill recorded from what the store held, or a pass taken from
    the starting kernels' bake, for its own alone."""
    producer = str((doc.get("meta") or {}).get("producer") or "")
    return not producer.startswith((BACKFILLED, STARTING)) or doc.get("kernel") == kernel


# ---- the verdicts a store held before these items existed -------------------------------------

#: the backfill's report, whose presence says the backfill ran in this data dir. A dot-file, so no
#: kernel's artifact (``D/<name>.json``) is ever at its path: no kernel name holds a dot.
BACKFILL_FILE = ".verification-backfill.json"
BACKFILL_SCHEMA = "lineinfo-split/verifications-backfill@1"
#: the kernels whose backfilled outcomes one transaction publishes (each holds a family lease while
#: its outcomes are prepared)
_PUBLISH_KERNELS = 100


def backfill(data_dir: str, workdir: str) -> dict:
    """Record, once per data dir, the verdicts the store held before these items existed, so a
    version made before them is judged as the gate judged it then -> the report :func:`backfill_report`
    reads back. A serve's start calls it before it takes any request (serve/server.py:_open_data).

    It trusts what that gate trusted: each kernel's live patch history, each derived version's
    frozen slice (``patch.json``) and the verdicts noted on the version since (``vnote`` items),
    whatever brought them into the store. So each outcome it records counts in its own kernel only
    (:func:`judge`). Only passes and failures are recorded, never a record whose sha256 a patches@1
    history minted at load, and every outcome's id is made of what it says, so a backfill that a
    kill cut short records the rest, and nothing twice, when it runs again. A version, a slice or a
    note that is not well formed is skipped, and the report counts the versions skipped.

    Its cost does not grow with the store's size in store connections: it reads the kernels, the
    edits' version rows with their publications, the notes and the outcomes on record once each, on
    one connection, publishes the new outcomes in transactions of _PUBLISH_KERNELS kernels, and
    reads each derived version's ``patch.json`` and each kernel's ``patches.json`` once.

    A derived version whose bytes it leaves with no settled outcome refuses to run until its edit is
    applied again. The report counts those (``unverdicted``) and lists them, and the serve's log
    says how many."""
    report = backfill_report(data_dir)
    if report is not None:
        return report
    path = os.path.join(data_dir, BACKFILL_FILE)
    # one scope for the store's connections: each read below reuses the first one it opens
    with locked(path), items.database.operation():
        report = backfill_report(data_dir)       # another serve of this data dir may have run it
        if report is None:
            report = _backfill(data_dir, workdir)
            atomic_write_json(path, report, indent=1)
            if report["unverdicted"] or report["skipped"]:     # only these need the person; the file lists all
                print(f"[verifications] {data_dir}: recorded {report['recorded']} verdict(s) the store "
                      f"held before verification records. {report['unverdicted']} of "
                      f"{report['derived_versions']} SASS-edited version(s) are left with none, so each "
                      f"refuses to run until its edit is applied again, and {report['skipped']} could "
                      f"not be read; {BACKFILL_FILE} lists them", flush=True)
    return report


def backfill_report(data_dir: str) -> Optional[dict]:
    """What :func:`backfill` found in this data dir, or None before it ran there: ``recorded``, how
    many outcomes it recorded; ``derived_versions``, how many versions an edit made; ``unverdicted``,
    how many of those it left with no settled outcome, which ``unverdicted_versions`` lists as
    ``{kernel, version_id}``; and ``skipped``, the versions it could not read, which
    ``skipped_versions`` lists the same way."""
    try:
        with open(os.path.join(data_dir, BACKFILL_FILE), encoding="utf-8") as f:
            report = json.load(f)
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) and report.get("schema") == BACKFILL_SCHEMA else None


def _backfill(data_dir: str, workdir: str) -> dict:
    from .items import lookups
    from .patch_stack import SHA_FROM_LOAD, _load_patches
    from .versions import (KIND as VERSION_KIND, NOTE_KIND, _merge_verdict, _normalize_descriptor,
                           content_id, frozen_slice, is_cubin_derived)
    # (sha256, kernel, patch id, outcome) -> (where it was found, version id, reason)
    found: dict = {}

    def gather(kernel, key, rec, where):
        sha = rec.get("sha256") if isinstance(rec, dict) else None
        if not (is_sha256(sha) and not rec.get(SHA_FROM_LOAD) and isinstance(key, str)
                and key.isascii() and key.isdecimal()):
            return
        outcome = outcome_of(rec)
        if outcome is not None:
            found.setdefault((sha.lower(), kernel, int(key), outcome),
                             (where, rec.get("version_id"), rec.get("invalidated_reason")))

    for kernel in items.heads.kernels(data_dir):
        for key, rec in (_load_patches(workdir, kernel).get("patches") or {}).items():
            gather(kernel, key, rec, "history")
    with items.reading(data_dir) as db:
        rows = db.execute(
            "SELECT iid,kernel,document FROM pubs WHERE kind=? AND json_valid(document) AND ("
            "json_extract(document,'$.meta.lineage.kind')='sass-patch' OR "
            "json_extract(document,'$.meta.lineage.cubin_derived')=1)", (VERSION_KIND,)).fetchall()
    # the publications of every derived version in one read, which answer each slice's path
    publications = lookups.Prefetched(data_dir)
    publications.read_prefixes(VERSION_KIND, {content_id(iid) or iid for iid, _kernel, _raw in rows})
    derived, skipped, own = [], [], {}
    for iid, kernel, raw in rows:
        try:
            desc = _normalize_descriptor(json.loads(raw)["meta"])
            if not is_cubin_derived(desc):
                continue
            if not (isinstance(desc.get("hashes"), dict) and isinstance(desc.get("resources"), dict)):
                raise ValueError("its hashes or resources are not objects")
            doc, pid = frozen_slice(data_dir, desc, rows=publications)
        except (AttributeError, KeyError, TypeError, ValueError):
            # as a pack can bring it: an import checks no version's meta
            skipped.append({"kernel": kernel, "version_id": iid})
            continue
        derived.append((kernel, desc.get("id"), cubin_sha256(desc)))
        if doc is not None:
            for key, rec in doc["patches"].items():
                gather(kernel, key, rec, "slice")
            own[iid] = (kernel, str(pid), doc["patches"][str(pid)])
    # a note holds a later verdict on its version's own patch (versions.note_verdicts)
    for note in items.list_items(data_dir, NOTE_KIND):
        meta, owner = note.get("meta"), note.get("owner")
        if not (isinstance(meta, dict) and isinstance(owner, dict)):
            continue
        kernel, key, rec = own.get(owner.get("id"), (None, None, None))
        if rec is not None and meta.get("patch_id") == key and isinstance(meta.get("verdict"), dict):
            noted = copy.deepcopy(rec)
            _merge_verdict(noted, meta["verdict"])
            gather(kernel, key, noted, "note")
    recorded = _publish_found(data_dir, found)
    # every outcome on record in one read, judged in memory by judge's own rule
    on_record: dict = {}
    for doc in items.list_items(data_dir, KIND):
        on_record.setdefault((doc.get("meta") or {}).get("cubin_sha256"), []).append(doc)
    unverdicted = [{"kernel": kernel, "version_id": vid} for kernel, vid, sha in derived
                   if _rule(data_dir, sha, kernel,
                            on_record.get(sha, []) if sha else []).state == UNSETTLED]
    return {"schema": BACKFILL_SCHEMA, "backfilled": utc_stamp(), "recorded": recorded,
            "derived_versions": len(derived), "unverdicted": len(unverdicted),
            "unverdicted_versions": unverdicted, "skipped": len(skipped),
            "skipped_versions": skipped}


def _publish_found(data_dir: str, found: dict) -> int:
    """Publish each outcome in ``found`` that is not on record yet, those of _PUBLISH_KERNELS
    kernels per transaction -> how many it published. A kernel that went meanwhile takes its
    outcomes with it."""
    by_kernel: dict = {}
    for (sha, kernel, pid, outcome), (where, vid, reason) in sorted(found.items()):
        said = hashlib.sha256(f"{kernel}\0{pid}\0{outcome}".encode()).hexdigest()[:24]
        by_kernel.setdefault(kernel, []).append({
            "kind": KIND, "id": f"{sha}.b{said}", "kernel": kernel,
            "meta": {"cubin_sha256": sha, "outcome": outcome, "producer": f"{BACKFILLED} {where}",
                     "patch_id": pid, "version_id": vid, "time": utc_stamp(),
                     **({"reason": reason} if reason and outcome == FAILED else {})}})
    have = items.existing_ids(data_dir, KIND, [r["id"] for rs in by_kernel.values() for r in rs])
    live = items.live_kernels(data_dir, by_kernel)
    groups = [due for due in ([r for r in records if r["id"] not in have]
                              for kernel, records in by_kernel.items() if kernel in live) if due]
    published = 0
    for start in range(0, len(groups), _PUBLISH_KERNELS):
        chunk = groups[start:start + _PUBLISH_KERNELS]
        try:
            items.publish_many(data_dir, [r for due in chunk for r in due])
            published += sum(map(len, chunk))
        except items.ItemError as exc:
            if exc.code != "kernel_gone":
                raise
            for due in chunk:           # a kernel went since the read of the live ones: each alone
                try:
                    items.publish_many(data_dir, due)
                    published += len(due)
                except items.ItemError as gone:
                    if gone.code != "kernel_gone":
                        raise
    return published
