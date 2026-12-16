"""A timed run's power and phased-timing payloads.

A phased run's interval table (up to 2000 rows with provenance) and a run's raw power series are
too big for a reply, the run record or the bench ledger, so they are run payloads beside the
run's ``.h5`` files, and replies, records and rows carry a compact summary and a ``power_get``
handle instead:

- ``<run_id>.phased.json.gz`` (kind ``phased``): each item's whole ``benchmark.phased`` block,
  keyed by side and then by round (original/patched for a Compare, a/b for a pair, :data:`SINGLE`
  for a single run or a ktime base). It is written as the reply is built, from the untrimmed
  blocks (:func:`keep`).
- ``<run_id>.power_raw.json.gz`` (kind ``power_raw``): each item's raw series
  (``bench_power_raw@1`` or ``@2``), keyed the same way. An inline series (KernelBox's artifact
  store off or failed) is written at once; one KernelBox stored as an artifact is copied in the
  background, through the boundary that ran the call, and KernelBox's copy is deleted then
  (:func:`drain`).

Both are written as scratch in ``<workdir>/<name>/runs/``, because they are made before the run's
row, and :func:`mirror` moves them into the run's payload items (items/run_payloads.py) once it is
stored; a copy that lands after that publishes a new ``power_raw`` payload in place of the old.
They go with their run. A run that nothing can store any more leaves them as scratch, which a
person's size rule removes like a run (serve/usage.py:scratch_tier).

**The artifact ledger.** ``<data_dir>/power_artifacts.jsonl`` is an append-only list of the
KernelBox artifacts still to copy or delete, kept in the data directory so no workdir removal
loses one. :func:`note_dispatch` writes each artifact id as soon as ``run_cubin_batch`` returns
(through ``kbox_client``'s dispatch hook, before any reply processing), so a pending-apply run,
a restaged call's first attempt and a phase-A run whose proof fails leave no orphan. :func:`keep`
then claims an artifact for its run (which items are which side and round); an artifact nobody
claims within :data:`UNCLAIMED_GRACE_S` is deleted uncopied. An entry clears once its copy and its
delete both succeeded, or once KernelBox says it holds no such artifact; a failed step stays and
the background worker retries it, after :data:`COPY_ATTEMPTS` failed copies it deletes without
one and writes the failure into the run's raw payload, and an entry whose boundary can no longer
reach it is given up after :data:`DELETE_ATTEMPTS` tries. The size rule's removal of scratch
files, :func:`mirror` and a copy's write share :func:`runs_locked`. Every claim names its run and
kernel: a kernel's removal makes its open claims delete-only (:func:`forget_kernel`), and the
drain reaps a claim whose run was not stored within :data:`UNCLAIMED_GRACE_S` or has gone since,
unless a held phase-A record still waits to store it, so its artifact is deleted uncopied. Under
``KBOX_MCP_OFFLINE`` the worker makes no call and leaves every entry as it is. The ledger's
reading half (:func:`fold`, :func:`run_series`) is power_ledger.py, outside the serve, and this
module writes and drains the ledger.
"""
from __future__ import annotations

import contextlib
import gzip
import json
import logging
import os
import re
import threading
from rsi_core import forksafe
import time
from typing import Dict, List, Optional, Tuple

from rsi_core.io import atomic_write_bytes, temp_target

from lineinfo_split import saved_endpoint
from lineinfo_split.items import run_items
from lineinfo_split.items.run_payloads import POWER_SUFFIX
# the ledger's reading half, outside the serve so the tutorial's starter pack reads it too
from lineinfo_split.power_ledger import COPY_ATTEMPTS, fold
from lineinfo_split.power_ledger import LEDGER_NAME, run_series  # noqa: F401  (power_ops.py and the tests read them here)
from lineinfo_split.power_ledger import events as _events, ledger_path as _ledger_path
from lineinfo_split.power_ledger import needs_copy as _needs_copy
from rsi_core import mcp as _mcp

__all__ = ["KINDS", "KIND_PHASED", "KIND_RAW", "SINGLE", "Item", "drain", "failed_series",
           "forget_kernel",
           "install", "keep", "mirror", "note_dispatch", "note_reaped", "payload_path",
           "read_payload", "runs_locked", "series_state"]

PAYLOAD_SCHEMA = "kscope-power-payload@1"
KIND_PHASED = "phased"
KIND_RAW = "power_raw"
KINDS = (KIND_PHASED, KIND_RAW)
_SUFFIX = POWER_SUFFIX     # a payload file's name after its run id, shared with the tutorial seed
#: the side key of a single run's (or a ktime base's) one item
SINGLE = "run"
#: an artifact no run claimed by then is deleted uncopied (a pending apply, a restaged
#: call's first attempt, a phase-A run that stored nothing)
UNCLAIMED_GRACE_S = 3600.0
#: a boundary that left the registry, or whose endpoint moved, can never reach the artifact
#: again, so its entry is given up (``abandoned``) after this many tries
DELETE_ATTEMPTS = 3
# KernelBox's refusal of an id it does not hold (kernelbox/mcp/tools/artifacts.py): the artifact
# is gone, which is what a delete wants (a delete that landed before a crash, a wiped volume)
_GONE = "unknown artifact_id"
# KernelBox's refusals that no retry from here can change (the artifact is another owner's or
# damaged, or the server keeps no artifacts): counted toward giving up, as an unreachable
# boundary is, rather than retried on every drain for as long as the serve
# runs
_PERMANENT = ("unknown or inaccessible artifact_id", "belongs to another",
              "artifact store is not configured", "cannot be read or deleted through MCP")
# KernelBox's refusal on a storeless server, which keeps no artifact store at all (its code
# ``storeless``, kernelbox/mcp/ephemeral_stores.py:STORELESS_CODE): a series left pending from before
# the server became storeless can never be read or deleted there, so its entry closes at once
_STORELESS = re.compile(r"\bstoreless: [^\n]* is off: this server keeps no store")
_log = logging.getLogger(__name__)
# how long an entry must keep failing that way before it closes, so a boundary that is only
# being edited or a token being rotated never loses an artifact for
# good
GIVE_UP_AFTER_S = 3600.0
# a ledger this long with most entries cleared is rewritten without them
_COMPACT_LINES = 400
# one artifact_read page (KernelBox reads at most 4 MiB a call)
_READ_CHUNK = 2 << 20
_CALL_TIMEOUT_S = 60.0
_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{24}$")
_RUN_ID_RE = re.compile(r"^rn_[0-9a-f]{24}$")


class Item:
    """One dispatched item of a run: the KernelBox call's item index, its side and round, the
    round's order ("AB"/"BA" for a Compare round, else None) and the worker's untrimmed
    ``benchmark`` block."""
    __slots__ = ("item", "side", "round", "order", "benchmark")

    def __init__(self, item: int, side: str, rnd: int, benchmark, order: Optional[str] = None):
        self.item, self.side, self.round = item, side, rnd
        self.order, self.benchmark = order, benchmark


def payload_path(runs_dir: str, run_id: str, kind: str) -> str:
    return os.path.join(runs_dir, run_id + _SUFFIX[kind])


def payload_kind(filename: str) -> Optional[Tuple[str, str]]:
    """``(run id, kind)`` of a run file's name (kind "h5" for the .h5), or None."""
    for kind, suf in (("h5", ".h5"), *_SUFFIX.items()):
        if filename.endswith(suf) and _RUN_ID_RE.match(filename[:-len(suf)]):
            return filename[:-len(suf)], kind
    return None


# a write's temporary file older than this is left over from a killed worker
_STALE_TMP_S = 3600.0
# the name an older serve gave a payload's temporary file: the run file's plus .<pid>.<thread>.tmp
_TMP_RE = re.compile(r"^(?P<file>.+)\.\d+\.[0-9a-f]+\.tmp$")


def _temp_of(name: str) -> Optional[str]:
    """The run file a temporary file's name is for, or None: rsi_core.io's
    ``.<file>.<12 hex>.tmp`` (the run's .h5 and its payloads), or an older serve's
    ``<file>.<pid>.<thread>.tmp``."""
    target = temp_target(name)
    if target is not None:
        return target or None
    m = _TMP_RE.match(name)
    return m.group("file") if m is not None else None


def stale_tmp(path: str, now: Optional[float] = None) -> bool:
    """A run file's temporary file (:func:`_write_gz`, run_h5's writers) that a killed worker
    left, older than :data:`_STALE_TMP_S`. Retention removes these, because :func:`payload_kind`
    never lists them."""
    file = _temp_of(os.path.basename(path))
    if file is None or payload_kind(file) is None:
        return False
    try:
        age = (now if now is not None else time.time()) - os.lstat(path).st_mtime
    except OSError:
        return False
    return age > _STALE_TMP_S


# ── payload files ────────────────────────────────────────────────────


def _gz(doc: dict) -> bytes:
    return gzip.compress(json.dumps(doc, separators=(",", ":"), default=str).encode("utf-8"),
                         compresslevel=6, mtime=0)


def _write_gz(path: str, doc: dict) -> int:
    data = _gz(doc)
    # no fsync: a run's payload, written as its reply is built
    atomic_write_bytes(path, data, fsync=False)
    return len(data)


def read_payload(path: str) -> Optional[dict]:
    """A payload file's document, or None when it is gone or unreadable."""
    try:
        if os.path.islink(path):
            return None
        with open(path, "rb") as f:
            doc = json.loads(gzip.decompress(f.read()))
    except (OSError, ValueError, EOFError):
        return None
    return doc if isinstance(doc, dict) and doc.get("schema") == PAYLOAD_SCHEMA else None


def _runs_dir(cfg, name: str) -> Optional[str]:
    from .validate import _artifact_subdir
    d, err = _artifact_subdir(cfg.workdir, name, "runs")
    return None if err is not None else d


def _doc(kind: str, run_id: str, name: str, entries: dict, **extra) -> dict:
    return {"schema": PAYLOAD_SCHEMA, "kind": kind, "run_id": run_id, "name": name,
            "entries": entries, **extra}


def mirror(cfg, run_id: str, name: str) -> list:
    """Move each scratch payload file of stored run ``run_id`` into its payload item -> the kinds
    moved. Advisory: a run whose row is not stored yet (a held phase-A run) is mirrored when it is
    (serve/phase_a_runs.py). A kind that already has its item (a copy published it from this
    scratch file) keeps the item."""
    from lineinfo_split.items import run_payloads
    d = _runs_dir(cfg, name)
    done = []
    if d is None or not run_id:
        return done
    with runs_locked(cfg.data_dir):
        for kind in KINDS:
            path = payload_path(d, run_id, kind)
            if not os.path.isfile(path) or os.path.islink(path):
                continue
            try:
                if run_payloads.newest(cfg.data_dir, run_id, kind) is not None:
                    os.unlink(path)
                elif run_payloads.attach(cfg.data_dir, name, run_id, kind, path):
                    done.append(kind)
            except Exception:                       # noqa: BLE001 - the scratch file stays
                continue
    return done


# ── the reply: write, then trim ──────────────────────────────────────


def _full_phased(b) -> Optional[dict]:
    ph = b.get("phased") if isinstance(b, dict) else None
    return ph if isinstance(ph, dict) and "schema" in ph else None


def series_state(raw) -> Tuple[str, Optional[dict]]:
    """What a ``benchmark.power.raw`` block holds -> ``(state, handle)``: "pending" (an
    artifact to copy), "inline" (the readings themselves), "failed" (none, with why) or
    "none" (no raw series asked), and kerneltools.power.raw_handle's view of it."""
    from kerneltools import power as bench_power
    h = bench_power.raw_handle(raw)
    if h is None:
        return "none", None
    return {"artifact": "pending", "inline": "inline"}.get(h["where"], "failed"), h


def keep(cfg, name: str, run_id: Optional[str], reply: dict, items: List[Item], *,
         sides: Optional[tuple] = None, execution_side: Optional[Tuple[str, int]] = None,
         boundary: Optional[str] = None, endpoint_id: Optional[str] = None) -> dict:
    """Store a timed run's payloads and trim ``reply`` -> ``{(side, round): handle}``.

    In order (design section 10.1): write the interval tables and any inline series from the
    untrimmed blocks in ``items``, claim the KernelBox artifacts for this run in the artifact
    ledger and queue their copy, then replace every holder of a block in ``reply`` (copy on
    write, so the worker's results and provenance keep their objects): a whole phased block
    becomes its compact summary with a ``power_get`` handle, a side's per-round summaries each
    get theirs, and inline readings leave ``power.raw``. ``sides`` names a two-sided reply's
    sides; ``execution_side`` is the (side, round) whose block provenance carries. A run with no
    ``run_id`` (a pending apply) stores nothing, and its artifacts are deleted uncopied."""
    phased_entries: Dict[str, dict] = {}
    raw_entries: Dict[str, dict] = {}
    raw_failed: Dict[str, dict] = {}
    claims: Dict[str, dict] = {}
    state: Dict[Tuple[str, int], str] = {}
    have_table = set()
    withheld = reply.get("timing_withheld") if isinstance(reply.get("timing_withheld"), str) \
        else None
    from kerneltools import phased as phased_timing
    for it in items:
        b = it.benchmark if isinstance(it.benchmark, dict) else {}
        key = (it.side, it.round)
        full = _full_phased(b)
        if full is not None:
            phased_entries.setdefault(it.side, {})[str(it.round)] = {
                "item": it.item, "order": it.order, "block": full}
            have_table.add(key)
        raw = (b.get("power") or {}).get("raw") if isinstance(b.get("power"), dict) else None
        st, h = series_state(raw)
        if st == "inline":
            try:
                raw_entries.setdefault(it.side, {})[str(it.round)] = {
                    "item": it.item, "body": phased_timing.decode_raw(raw)}
            except ValueError:
                st = "failed"
        elif st == "pending":
            c = claims.setdefault(h["artifact_id"], {})
            c[str(h["item"] if h["item"] is not None else it.item)] = [it.side, it.round]
        state[key] = st
    runs_dir = _runs_dir(cfg, name) if run_id else None
    if runs_dir is None:
        # nothing can be kept under a run: every artifact goes uncopied
        for aid in claims:
            _append(cfg.data_dir, {"ev": "claim", "id": aid, "run_id": None,
                                   "boundary": boundary, "endpoint_id": endpoint_id})
        state = {k: ("none" if v == "none" else "unkept") for k, v in state.items()}
    else:
        if phased_entries:
            _write_gz(payload_path(runs_dir, run_id, KIND_PHASED),
                      _doc(KIND_PHASED, run_id, name, phased_entries,
                           **({"withheld": withheld} if withheld else {})))
        if raw_entries or raw_failed:
            _write_gz(payload_path(runs_dir, run_id, KIND_RAW),
                      _doc(KIND_RAW, run_id, name, raw_entries,
                           **({"failed": raw_failed} if raw_failed else {}),
                           **({"withheld": withheld} if withheld else {})))
        for aid, mapping in claims.items():
            # a withheld run's copied series is withheld too
            _append(cfg.data_dir, {"ev": "claim", "id": aid, "run_id": run_id, "name": name,
                                   "dir": runs_dir, "map": mapping, "boundary": boundary,
                                   "endpoint_id": endpoint_id,
                                   **({"withheld": withheld} if withheld else {})})
    handles = {}
    for key, st in state.items():
        if run_id is None or (st in ("none", "unkept") and key not in have_table):
            continue
        h = {"op": "power_get", "run_id": run_id, "round": key[1], "series": st,
             "intervals": key in have_table, "boundary": boundary}
        if key[0] != SINGLE:
            h["side"] = key[0]
        handles[key] = h
    for key in have_table:
        if key not in handles and run_id is not None:
            handles[key] = {"op": "power_get", "run_id": run_id, "round": key[1],
                            "series": "none", "intervals": True, "boundary": boundary,
                            **({"side": key[0]} if key[0] != SINGLE else {})}
    _trim_reply(reply, handles, sides=sides, execution_side=execution_side)
    if handles:
        reply["power"] = record_fields(reply, handles, sides=sides)["power"]
    if run_id is not None and (phased_entries or raw_entries or claims):
        queue(cfg)
    return handles


def _trim_phased(ph, key: Tuple[str, int], handles: dict):
    from .timing_verdict import compact_phased
    if isinstance(ph, list):
        out = []
        for c in ph:
            if isinstance(c, dict) and c.get("compact"):
                h = handles.get((key[0], c.get("round", key[1])))
                c = dict(c, **({"power_get": h} if h else {}))
            out.append(c)
        return out
    if isinstance(ph, dict) and ("schema" in ph or ph.get("compact")):
        c = compact_phased(ph)
        h = handles.get((key[0], c.get("round", key[1])) if isinstance(c, dict) else key)
        return dict(c, **({"power_get": h} if h else {})) if isinstance(c, dict) else c
    return ph


def _trim_block(b, key: Tuple[str, int], handles: dict):
    """A copy of block ``b`` that holds no interval table and no inline readings."""
    from .timing_verdict import slim_power
    if not isinstance(b, dict):
        return b
    out = dict(b)
    if "phased" in out:
        out["phased"] = _trim_phased(out["phased"], key, handles)
    if isinstance(out.get("power"), dict):
        p = slim_power(out["power"])
        h = handles.get(key) if isinstance(p.get("raw"), dict) else None
        out["power"] = dict(p, power_get=h) if h else p
    return out


def _trim_reply(reply: dict, handles: dict, *, sides=None, execution_side=None) -> None:
    """Every holder of a benchmark block in ``reply`` (design section 10.1, decision 8):
    ``benchmark``, provenance's ``execution.benchmark`` (and the run record's), each side's
    block, every round item, and ``withheld_rounds_raw``'s blocks and items."""
    single = (SINGLE, 0)
    ex_key = execution_side or single
    if "benchmark" in reply:
        reply["benchmark"] = _trim_block(reply["benchmark"], single, handles)
    for holder in (reply.get("execution"), (reply.get("run") or {}).get("execution")
                   if isinstance(reply.get("run"), dict) else None):
        if isinstance(holder, dict) and "benchmark" in holder:
            holder["benchmark"] = _trim_block(holder["benchmark"], ex_key, handles)
    for s in sides or ():
        sp = reply.get(s)
        if isinstance(sp, dict) and "benchmark" in sp:
            sp["benchmark"] = _trim_block(sp["benchmark"], (s, 0), handles)
    br = reply.get("bench_rounds")
    for it in (br.get("items") or ()) if isinstance(br, dict) else ():
        if isinstance(it, dict) and "benchmark" in it:
            it["benchmark"] = _trim_block(it["benchmark"],
                                          (it.get("side") or SINGLE, it.get("round") or 0),
                                          handles)
    raw = reply.get("withheld_rounds_raw")
    if isinstance(raw, dict):
        for k, v in list(raw.items()):
            if k == "items":
                for it in v or ():
                    if isinstance(it, dict) and "benchmark" in it:
                        it["benchmark"] = _trim_block(
                            it["benchmark"], (it.get("side") or SINGLE, it.get("round") or 0),
                            handles)
            elif k == "benchmark":
                raw[k] = _trim_block(v, single, handles)
            elif k == "execution":
                raw[k] = _trim_block(v, ex_key, handles)
            elif sides and k in sides:
                raw[k] = _trim_block(v, (k, 0), handles)


def _lean_rounds(rounds: list) -> dict:
    """A side's per-round compact summaries as its run record keeps them: the first round's
    whole, which the card draws, and for each round its measured phase's time per launch, mean
    power, and SM clock and temperature at its start and end. rindex.json is append-only and
    parsed whole, and the whole list cost a phased Compare's record about 15 KB;
    power_get reads any round's whole block."""
    kept = [r for r in rounds if isinstance(r, dict)]
    lean = []
    for r in kept:
        m = next((x for x in r.get("phases") or [] if isinstance(x, dict)
                  and x.get("name") == "measured"), {})
        lean.append({"round": r.get("round"),
                     "per_launch_us": (r.get("measured") or {}).get("per_launch_us"),
                     "mean_w": m.get("mean_w"), "sm_mhz": m.get("sm_mhz"),
                     "temp_c": m.get("temp_c")})
    return {"summary": kept[0] if kept else None, "rounds": lean}


def record_fields(reply: dict, handles: dict, *, sides=None, summaries: bool = True) -> dict:
    """What a run record keeps of a run's power (design section 10.1): ``power`` with the
    compact phased summary (a side's rounds under its name, as :func:`_lean_rounds` keeps them)
    and each ``power_get`` handle, so the card can draw the phase summaries once the series is
    gone. ``summaries``
    False leaves the summaries to a row that already holds them (a pair's row keeps
    ``bench_rounds``, whose round items carry them). {} for a run that kept nothing."""
    if not handles:
        return {}
    out: dict = {"handles": [dict(h) for _k, h in sorted(handles.items(),
                                                        key=lambda kv: (kv[0][0], kv[0][1]))]}
    if not summaries:
        pass
    elif sides:
        for s in sides:
            ph = ((reply.get(s) or {}).get("benchmark") or {}).get("phased")
            if isinstance(ph, list):
                ph = _lean_rounds(ph)
            if ph is not None:
                out.setdefault("phased", {})[s] = ph
    else:
        ph = (reply.get("benchmark") or {}).get("phased")
        if ph is not None:
            out["phased"] = ph
    return {"power": out}


# ── the artifact ledger ──────────────────────────────────────────────

_ledger_lock = forksafe.fresh(threading.Lock())


@contextlib.contextmanager
def _locked(data_dir: str):
    """The ledger's lock, held by every append and by a compaction's rewrite, on a file of
    its own so a rewrite's replace never strands an append on the old file."""
    import fcntl
    with _ledger_lock:
        fd = os.open(_ledger_path(data_dir) + ".lock",
                     os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


def _rewrite(path: str, data: bytes) -> None:
    """Replace the ledger whole, under its lock. Flushed first, because a torn rewrite would lose
    every artifact still to copy or delete, and it is rare (a kernel's delete, a compaction);
    owner-only, as :func:`_append` creates it."""
    atomic_write_bytes(path, data, create_mode=0o600, fsync=True)


def _append(data_dir: str, ev: dict) -> None:
    """One ledger line, appended under the ledger's lock (never on a symlink). A URL in its words
    (a failure's ``why``) is kept as its endpoint's digest (saved_endpoint.py), whatever
    KSCOPE_KEEP_ENDPOINT_URLS says."""
    line = (json.dumps(saved_endpoint.saved(dict(ev, t=round(time.time(), 3)), keep=False),
                       separators=(",", ":"), default=str) + "\n").encode("utf-8")
    with _locked(data_dir):
        fd = os.open(_ledger_path(data_dir), os.O_WRONLY | os.O_CREAT | os.O_APPEND
                     | os.O_NOFOLLOW, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)


def _open(e: dict) -> bool:
    return not e["deleted"]


def note_dispatch(data_dir: str, results, book: Optional[dict] = None) -> None:
    """``kbox_client.run_cubin_batch``'s hook: one ledger line per KernelBox artifact the call's
    results name (a raw power series), written before any reply processing. Advisory."""
    seen = set()
    for r in results or ():
        b = r.get("benchmark") if isinstance(r, dict) else None
        p = b.get("power") if isinstance(b, dict) else None
        raw = p.get("raw") if isinstance(p, dict) else None
        art = raw.get("artifact") if isinstance(raw, dict) else None
        aid = art.get("id") if isinstance(art, dict) else None
        if isinstance(aid, str) and _ARTIFACT_ID_RE.match(aid) and aid not in seen:
            seen.add(aid)
    for aid in sorted(seen):
        try:
            _append(data_dir, {"ev": "add", "id": aid,
                               "boundary": (book or {}).get("boundary") or "",
                               "endpoint_id": (book or {}).get("endpoint_id")})
        except OSError:
            pass


def note_reaped(data_dir: str, run_ids) -> None:
    """Runs whose files retention or a delete removed: an artifact they claimed and that is
    not copied yet is deleted uncopied."""
    ids = sorted({r for r in run_ids or () if isinstance(r, str)})
    if ids:
        with contextlib.suppress(OSError):
            _append(data_dir, {"ev": "reaped", "run_ids": ids})


def forget_kernel(data_dir: str, name: str) -> None:
    """A removed kernel's open claims become delete-only, without its name or directory: each
    artifact is deleted uncopied, and the ledger keeps nothing of the kernel but the artifact
    ids it still has to delete."""
    if not os.path.exists(_ledger_path(data_dir)):
        return
    with _locked(data_dir):
        from ..items.workspace_records import redact_power_events
        path = _ledger_path(data_dir)
        with open(path, 'rb') as source:
            content = source.read()
        redacted = redact_power_events(content, {name})
        if redacted == content:
            return
        _rewrite(path, redacted)


def note_reaped_dir(data_dir: str, runs_dir: str) -> None:
    """Every run an open entry claims in ``runs_dir``, which a delete removes whole, whether or
    not a catalog row names it yet. A runs directory that is a link, or whose kernel directory
    is one, belongs to no kernel being deleted: the delete removes only the link, so nothing it
    points at is reaped."""
    if os.path.islink(runs_dir) or os.path.islink(os.path.dirname(runs_dir)):
        return
    real = os.path.realpath(runs_dir)
    note_reaped(data_dir, [c["run_id"] for e in fold(data_dir).values() if _open(e)
                           for c in [e.get("claim") or {}]
                           if c.get("run_id") and c.get("dir")
                           and os.path.realpath(c["dir"]) == real])


# ── the background worker ────────────────────────────────────────────

_queue_lock = forksafe.fresh(threading.Lock())
_queued: Dict[str, dict] = {}
_worker: List[Optional[threading.Thread]] = [None]
_installed: List[Optional[str]] = [None]


# how often an op may start a drain of entries an earlier op left (a failed copy, an artifact
# no run claimed)
_DRAIN_EVERY_S = 300.0
_last_drain: Dict[str, float] = {}


def install(cfg) -> None:
    """Point ``kbox_client``'s dispatch hook at ``cfg``'s artifact ledger (serve/op_worker.py
    calls it before each op), and queue a drain of what earlier ops left, at most every
    :data:`_DRAIN_EVERY_S`."""
    from .. import kbox_client
    _installed[0] = cfg.data_dir
    hooks = kbox_client._DISPATCH_HOOKS
    if _dispatch_hook not in hooks:
        hooks.append(_dispatch_hook)
    now = time.monotonic()
    if now - _last_drain.get(cfg.data_dir, -_DRAIN_EVERY_S) < _DRAIN_EVERY_S:
        return
    _last_drain[cfg.data_dir] = now
    try:
        if os.path.getsize(_ledger_path(cfg.data_dir)) > 0 and _offline() is None:
            queue(cfg)
    except OSError:
        pass


def _dispatch_hook(results, book) -> None:
    d = _installed[0]
    if d:
        note_dispatch(d, results, book)


def queue(cfg) -> None:
    """Drain ``cfg``'s artifact ledger on a background thread: never on the reply path."""
    with _queue_lock:
        q = _queued.setdefault(cfg.data_dir, {"cfg": cfg})
        q["cfg"] = cfg
        if _worker[0] is not None and _worker[0].is_alive():
            return
        t = threading.Thread(target=_run_queue, daemon=True, name="kscope-power-store")
        _worker[0] = t
    t.start()


def _run_queue() -> None:
    while True:
        with _queue_lock:
            if not _queued:
                _worker[0] = None
                return
            data_dir, q = _queued.popitem()
        cfg = q["cfg"]
        with contextlib.suppress(Exception):
            drain(cfg)


def _offline() -> Optional[str]:
    try:
        return _mcp.offline_reason()
    except Exception as e:                      # noqa: BLE001 - unknown means do not call
        return f"{type(e).__name__}: {e}"


class _Unreachable(RuntimeError):
    """The boundary that ran the call can no longer reach its artifact."""


@contextlib.contextmanager
def _through(boundary: Optional[str], endpoint_id: Optional[str]):
    """The boundary that ran the call, for this thread's calls; refuses one the registry no
    longer defines, or whose endpoint moved (``endpoint_id``, the keyed digest of the URL that ran
    the call, saved_endpoint.py). A call a page worker sent through a person's page names
    rsi_core.mcp.RELAY_URL's digest, and only such a worker reaches it again, so any other process
    leaves it for one, as a page worker leaves a URL's entry, uncounted. An entry with no
    ``endpoint_id`` (a line from before digests that named no endpoint, or a call recorded while its
    process could not read the endpoint key) is checked by its boundary alone, as such a line always
    was. A digest that matches the endpoint no more is refused as unreachable, also when this
    install's key is new since (a lost key file): it can never be checked again. A registry that
    cannot be read, or an endpoint that cannot be resolved now, says nothing about the boundary, so
    it is retried and never counted toward giving up; a key that
    cannot be read now stops the whole drain the same way (:func:`drain`)."""
    from .. import kbox_client
    where = repr(boundary or "(the single one)")
    relayed = endpoint_id is not None and endpoint_id == saved_endpoint.endpoint_id(_mcp.RELAY_URL)
    if endpoint_id and relayed != _mcp.relayed():
        raise RuntimeError(
            f"boundary {where}: the call ran through a person's page, which only a worker that holds the page's "
            "relay reaches" if relayed else
            f"boundary {where}: this worker reaches only its person's own KernelBox, through their page")
    if boundary:
        try:
            names = _mcp.load_boundaries()[0]
        except kbox_client.KboxMcpError as e:
            raise RuntimeError(f"the boundary registry cannot be read: {e}") from e
        if boundary not in names:
            raise _Unreachable(f"boundary {boundary!r} is no longer defined here")
    with _mcp.using(boundary or _mcp.UNNAMED):
        if endpoint_id:
            now = saved_endpoint.current_url()
            if now is None:
                raise RuntimeError(f"boundary {where} has no endpoint here now")
            now_id = saved_endpoint.endpoint_id(now)
            if now_id is None:
                raise RuntimeError("the endpoint key cannot be read here now, so the endpoint cannot be "
                                   f"checked (set {saved_endpoint.KEY_FILE_ENV})")
            if now_id != endpoint_id:
                raise _Unreachable(f"boundary {where} now answers at another endpoint than the one that ran "
                                   "the call, or this install's endpoint key is new since then, which "
                                   "leaves the endpoint that ran it unverifiable")
        yield


def _read_artifact(aid: str) -> dict:
    config = _mcp.resolve_config(prefer_admin=True)
    chunks, offset = [], 0
    while True:
        page = _mcp.call("artifact_read", {"artifact_id": aid, "offset": offset,
                                           "max_bytes": _READ_CHUNK,
                                           "decode_json": False},
                         timeout_s=_CALL_TIMEOUT_S, config=config)
        content = page.get("content")
        if not isinstance(content, str):
            raise ValueError(f"artifact {aid} returned no content at {offset}")
        chunks.append(content)
        got = page.get("bytes") or len(content)
        offset += got
        total = page.get("total_bytes")
        if page.get("eof") or got <= 0 or (total is not None and offset >= total):
            break
    return json.loads("".join(chunks))


def _delete_artifact(aid: str) -> None:
    _mcp.call("artifact_delete", {"artifact_id": aid}, timeout_s=_CALL_TIMEOUT_S,
              config=_mcp.resolve_config(prefer_admin=True))


@contextlib.contextmanager
def runs_locked(data_dir: Optional[str]):
    """Held by the size rule while it removes a run's scratch files and notes it reaped
    (serve/usage.py:_remove_scratch), by :func:`mirror` while it moves them into the run's items,
    and by a copy while it re-checks its run and writes the series, so a copy that was reading
    KernelBox while its run was reaped never writes the run's payload
    back. The lock is items/run_payloads.py:scratch_locked, which a scratch file's move into
    its item and a background .h5 fetch's replace take too (serve/h5_fetch.py)."""
    from lineinfo_split.items import run_payloads
    with run_payloads.scratch_locked(data_dir):
        yield


def _run_kept(cfg, aid: str, c: dict) -> bool:
    """Under :func:`runs_locked`: the claim still names a run nobody reaped, and its runs
    directory is still there."""
    now = (fold(cfg.data_dir).get(aid) or {}).get("claim") or {}
    return (bool(now.get("run_id")) and now.get("run_id") == c.get("run_id")
            and os.path.isdir(c["dir"]) and not os.path.islink(c["dir"]))


def _raw_doc(doc: Optional[dict], c: dict) -> dict:
    cur = doc or _doc(KIND_RAW, c["run_id"], c.get("name") or "", {})
    if c.get("withheld") and not cur.get("withheld"):
        cur["withheld"] = c["withheld"]
    return cur


def _current_raw(cfg, c: dict) -> Tuple[dict, Optional[str]]:
    """Under :func:`runs_locked`: the claim's run's raw payload as it stands (its payload item's
    once the run is stored, else its scratch file's), and the scratch path."""
    from lineinfo_split.items import run_payloads
    scratch = payload_path(c["dir"], c["run_id"], KIND_RAW)
    doc = run_payloads.newest(cfg.data_dir, c["run_id"], KIND_RAW)
    got = read_payload(run_payloads.file_path(cfg.data_dir, doc)) if doc is not None else None
    if got is None:
        got = read_payload(scratch)
    return _raw_doc(got, c), scratch


def _put_raw(cfg, c: dict, cur: dict, scratch: str) -> None:
    """Under :func:`runs_locked`: keep ``cur`` as the run's raw payload, as a new payload item
    when the run is stored (the scratch file then goes), else as its scratch file."""
    from lineinfo_split.items import run_payloads
    if c.get("name") and run_payloads.publish_bytes(
            cfg.data_dir, c["name"], c["run_id"], KIND_RAW, os.path.basename(scratch),
            _gz(cur)) is not None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(scratch)
        return
    _write_gz(scratch, cur)


def _copy(cfg, aid: str, e: dict) -> bool:
    """Read the artifact and write each claimed item's series into the run's payload, beside
    any series already there -> False when the run was reaped meanwhile, so nothing was
    written."""
    from kerneltools import phased as phased_timing
    c = e["claim"]
    doc = _read_artifact(aid)
    if not os.path.isdir(c["dir"]) or os.path.islink(c["dir"]):
        raise RuntimeError("the run's directory is gone")
    bodies = {}
    for item, (side, rnd) in (c.get("map") or {}).items():
        bodies[(side, str(rnd))] = (int(item), phased_timing.decode_artifact_item(
            doc, int(item), label=f"artifact {aid}"))
    with runs_locked(cfg.data_dir):
        if not _run_kept(cfg, aid, c):
            return False
        cur, scratch = _current_raw(cfg, c)
        for (side, rnd), (item, body) in bodies.items():
            cur["entries"].setdefault(side, {})[rnd] = {"item": item, "body": body}
        cur["artifact"] = {"id": aid, "boundary": e["boundary"]}
        _put_raw(cfg, c, cur, scratch)
    return True


def _abandon_storeless(cfg, aid: str, e: dict, why: str, out: dict) -> None:
    """Close the entry of a series its KernelBox, now storeless, can neither return nor delete: its
    run keeps that answer, the ledger records ``abandoned`` once, and one log line says so."""
    with contextlib.suppress(Exception):
        _note_given_up(cfg, aid, dict(e, why=why))
    _append(cfg.data_dir, {"ev": "abandoned", "id": aid, "why": why, "storeless": True})
    out["abandoned"] = out.get("abandoned", 0) + 1
    _log.warning("Power series %s was abandoned: its KernelBox is storeless and keeps no artifact.", aid)


def _note_given_up(cfg, aid: str, e: dict) -> None:
    """A run whose series could not be copied keeps that answer in its own raw payload, which
    goes with the run, because compaction drops the ledger's closed entries and the failure's
    reason with them."""
    c = e.get("claim") or {}
    if not c.get("run_id") or not c.get("dir"):
        return
    with runs_locked(cfg.data_dir):
        if not _run_kept(cfg, aid, c):
            return
        cur, scratch = _current_raw(cfg, c)
        # the copy's own failure is why the series was lost, never a later delete's, and an
        # answer already written stays
        why = saved_endpoint.redact_text(e.get("copy_why") or e.get("why") or "the copy failed")
        wrote = False
        for _item, (side, rnd) in (c.get("map") or {}).items():
            if (str(rnd) not in (cur["entries"].get(side) or {})
                    and failed_series(cur, side, rnd) is None):
                cur.setdefault("failed", {}).setdefault(side, {})[str(rnd)] = {
                    "why": why, "boundary": e.get("boundary"), "artifact_id": aid}
                wrote = True
        if not wrote:
            return
        _put_raw(cfg, c, cur, scratch)


def failed_series(doc, side: str, rnd: int) -> Optional[dict]:
    """The given-up copy that a raw payload records for ``side`` and ``rnd`` (``{why,
    boundary, artifact_id}``), or None."""
    got = (((doc or {}).get("failed") or {}).get(side) or {}).get(str(rnd))
    return got if isinstance(got, dict) else None


def _why(exc: BaseException) -> str:
    """A drain's failure as a ledger line keeps it: redacted before it is cut, so no part of a host
    stays (saved_endpoint.py)."""
    return saved_endpoint.redact_text(f"{type(exc).__name__}: {exc}", keep=False)[:300]


def not_kept(exc: BaseException) -> str:
    """The ``power_note`` of a run whose payloads :func:`keep` refused with ``exc``, redacted before it
    is cut (saved_endpoint.py)."""
    return saved_endpoint.redact_text(f"power payloads not kept: {type(exc).__name__}: {exc}")[:300]


def drain(cfg) -> dict:
    """Copy and delete what the ledger holds -> counts. One drain at a time per data dir (a
    file lock); under ``KBOX_MCP_OFFLINE``, and while this process cannot read the endpoint key
    that checks each entry's endpoint (saved_endpoint.py), it returns at once with why in
    ``offline``, calls nothing and counts nothing, so a key outage never gives an entry up."""
    import fcntl
    from .phase_a_runs import held_runs
    out = {"copied": 0, "deleted": 0, "failed": 0, "offline": None}
    why = _offline() or saved_endpoint.key_problem()
    if why is not None:
        out["offline"] = why
        return out
    lock_path = _ledger_path(cfg.data_dir) + ".drain.lock"
    try:
        lk = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError:
        return out
    try:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return out                          # another process drains
        now = time.time()
        for aid, e in fold(cfg.data_dir).items():
            if not _open(e):
                continue
            unclaimed = e["claim"] is None
            if unclaimed and (now - float(e.get("t") or now)) < UNCLAIMED_GRACE_S:
                continue                        # its run may still claim it
            c = e["claim"] or {}
            if c.get("run_id") and not e["copied"] \
                    and (now - float(e.get("t") or now)) >= UNCLAIMED_GRACE_S \
                    and not run_items.stored(cfg.data_dir, c["run_id"]) \
                    and not held_runs(cfg.workdir, c.get("name") or "", [c["run_id"]]):
                # its run was never stored, or has gone since, and no held phase-A record waits to
                # store it (its build's verify can take days): nothing will read the series
                note_reaped(cfg.data_dir, [c["run_id"]])
                e = dict(e, claim=dict(c, run_id=None, reaped=True))
            try:
                with _through(e["boundary"], e["endpoint_id"]):
                    if _needs_copy(e):
                        try:
                            copied = _copy(cfg, aid, e)
                        except Exception as exc:    # noqa: BLE001 - kept, retried
                            why = _why(exc)
                            if _STORELESS.search(str(exc)):
                                _abandon_storeless(cfg, aid, e, why, out)
                                continue
                            _append(cfg.data_dir, {"ev": "failed", "id": aid, "step": "copy",
                                                   "why": why})
                            out["failed"] += 1
                            continue
                        if copied:
                            _append(cfg.data_dir, {"ev": "copied", "id": aid})
                            out["copied"] += 1
                    elif not e["copied"] and e["copy_failures"] >= COPY_ATTEMPTS:
                        with contextlib.suppress(Exception):
                            _note_given_up(cfg, aid, e)
                    _delete_artifact(aid)
            except Exception as exc:            # noqa: BLE001 - kept, retried
                why = _why(exc)
                if _GONE in str(exc):
                    # KernelBox no longer holds it, so the delete's goal is met and the entry
                    # clears instead of failing on every drain
                    _append(cfg.data_dir, {"ev": "deleted", "id": aid, "gone": why})
                    out["deleted"] += 1
                    continue
                if _STORELESS.search(str(exc)):
                    _abandon_storeless(cfg, aid, e, why, out)
                    continue
                far = isinstance(exc, _Unreachable) or any(m in str(exc) for m in _PERMANENT)
                since = e.get("unreachable_since") or now
                _append(cfg.data_dir, {"ev": "failed", "id": aid, "step": "delete", "why": why,
                                       **({"unreachable": True, "since": since} if far else {})})
                out["failed"] += 1
                if (far and e["unreachable"] + 1 >= DELETE_ATTEMPTS
                        and now - since >= GIVE_UP_AFTER_S):
                    # nothing here can reach it again: its run keeps the answer, and the entry
                    # closes rather than retrying on every drain
                    with contextlib.suppress(Exception):
                        _note_given_up(cfg, aid, dict(e, why=why))
                    _append(cfg.data_dir, {"ev": "abandoned", "id": aid, "why": why})
                continue
            _append(cfg.data_dir, {"ev": "deleted", "id": aid})
            out["deleted"] += 1
        _compact(cfg.data_dir)
    finally:
        os.close(lk)
    return out


def _bounded_failures(evs: list) -> list:
    """``evs`` with each entry's ``failed`` lines cut to the newest ones a count can still
    need (:data:`COPY_ATTEMPTS` copy failures, :data:`DELETE_ATTEMPTS` unreachable ones and as
    many other delete failures, each kind apart, so ordinary failures never push out the ones
    giving up counts), so an entry that keeps failing does not
    grow the ledger."""
    cap = {"copy": COPY_ATTEMPTS, "delete": DELETE_ATTEMPTS, "unreachable": DELETE_ATTEMPTS}
    seen: Dict[Tuple[str, str], int] = {}
    keep = []
    for ev in reversed(evs):
        if ev["ev"] == "failed":
            k = (ev.get("id"), "copy" if ev.get("step") == "copy"
                 else "unreachable" if ev.get("unreachable") else "delete")
            seen[k] = seen.get(k, 0) + 1
            if seen[k] > cap[k[1]]:
                continue
        keep.append(ev)
    return keep[::-1]


def _compact(data_dir: str) -> None:
    """Rewrite a long ledger without its cleared entries, and with each open entry's failures
    bounded, under the ledger's lock. A ``reaped`` line stays while an open entry's claim
    names one of its runs. A line written before the ledger kept digests leaves with its URLs
    as their keyed digests (saved_endpoint.py), the ``endpoint`` that fold reads included and
    whatever KSCOPE_KEEP_ENDPOINT_URLS says, but one whose URL cannot be digested now (no endpoint
    key) stays as it is, so its endpoint is still checked once a key can be read."""
    path = _ledger_path(data_dir)
    if len(_events(data_dir)) < _COMPACT_LINES:
        return
    with _locked(data_dir):
        evs = _events(data_dir)
        keep_ids = {aid for aid, e in fold(data_dir).items() if _open(e)}
        claimed = {ev.get("run_id") for ev in evs
                   if ev["ev"] == "claim" and ev.get("id") in keep_ids}
        kept = [ev if saved_endpoint.undigested(ev) else
                saved_endpoint.saved(saved_endpoint.scrub(dict(ev), keep=False), keep=False)
                for ev in _bounded_failures([
                    ev for ev in evs if ev.get("id") in keep_ids
                    or (ev["ev"] == "reaped" and claimed & set(ev.get("run_ids") or ()))])]
        if kept == evs:
            return
        data = "".join(json.dumps(ev, separators=(",", ":"), default=str) + "\n"
                       for ev in kept).encode("utf-8")
        _rewrite(path, data)
