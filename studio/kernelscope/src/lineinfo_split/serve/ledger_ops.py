"""Per-artifact bench ledger: every benchmark that flowed through /api/sassrun,
at ``<workdir>/<name>/bench_ledger.json``.

A benchmark is the only run output not reproducible from persisted bytes, and
``rindex.json`` carries no timing, so this file holds the numbers.
:func:`_record_bench_run` (advisory, never fails a run) writes 0-2 rows from the
response payload itself, so the ledger cannot disagree with the client;
:func:`_op_bench_ledger` serves POST /api/bench_ledger. One row per benchmarked
side::

    {"t": epoch_int, "function": str,
     "side": "original"|"patched"|"ref",
     "gpu_type": str|None, "cubin_sha256": str, "version_id": str|None,
     "patch_id": int, "run_id": str|None,
     "median_ms": float, ...spread..., "n": iters,
     "ref_version_id": str, "patch": "ref"}    # ref rows only

``side`` names what the measured bytes were, not the response slot: a
ref-compare puts the frozen reference in slot 0 and this artifact's unpatched
cubin in slot 1. A bench_pair run (serve/pair_ops.py) writes one row per side with
``mode: "pair"``, ``pair_id`` (its run id), ``pair_side`` ("a" or "b", slot 0 or 1)
and, on b's row, the pair's call (``pair_call``, ``pair_delta_pct``,
``pair_noise_pct``, ``pair_why_code``); ``bench_ledger {pair}`` reads them back.
Rows written since bench_pair also keep ``shape``, ``plan`` and ``input_layers``,
which the same-board hint of ``vs`` needs to propose a pair. A reference is never a baseline or a best. Timing fields mirror
kernelbox ``_bench_format`` verbatim, minus ``samples_ms``. The lock sidecar and
the ledger are opened ``O_NOFOLLOW``: the shared ``cli._locked_json_index``
writer would truncate a planted symlink's target.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import math
import os
import sys
import time
from typing import Optional, Tuple

from rsi_core.io import atomic_write_json

from . import timing_verdict as tv
from .math_ab import lead_with_math_warning, version_nvcc_flags
from .patches import _find_cubin, _no_cubin_refusal
from .validate import _OpConfig, _artifact_dir, _ms, _req_name

_LEDGER_SCHEMA = "lineinfo-split/bench_ledger@1"
_LEDGER_FILE = "bench_ledger.json"
# ~200 bytes a row: 1000 rows load whole and keep a day of A/B benching.
_LEDGER_MAX_ENTRIES = 1000

# Allowlist of kernelbox/_bench_format.py names: keeps samples_ms out and a new
# worker field from changing the row shape.
_BENCH_STAT_KEYS = ("median_ms", "median_us", "min_ms", "max_ms", "mean_ms",
                    "iqr_ms", "stddev_ms", "cv", "mean_ci95_ms")

# What O_NOFOLLOW raises on a symlink: ELOOP on Linux, EMLINK/EFTYPE on the BSDs.
_SYMLINK_ERRNOS = frozenset(
    e for e in (errno.ELOOP, getattr(errno, "EMLINK", None),
                getattr(errno, "EFTYPE", None)) if e is not None)


class LedgerRefusal(Exception):
    """The ledger or its lock is a symlink: refused, never followed."""


def bench_ledger_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, _LEDGER_FILE)


def _open_nofollow(path: str, flags: int, mode: int = 0o644, *,
                   ledger: str = "the bench ledger",
                   feature: str = "the ledger") -> int:
    """``os.open`` that refuses a symlink at the final component, in one step
    (an lstat first would leave a swap window)."""
    try:
        return os.open(path, flags | os.O_NOFOLLOW, mode)
    except OSError as e:
        if e.errno in _SYMLINK_ERRNOS:
            raise LedgerRefusal(
                f"{path} is a symlink — {ledger} refuses to follow "
                "it (a link here would aim this server's reads, and its "
                "lock's truncating open, at a file outside the workdir); "
                f"delete the link to re-enable {feature}")
        raise


def _read_ledger_json(path: str, **words):
    """The parsed ledger, or None when absent. No ``os.path.exists`` pre-test:
    it follows links, so a dangling planted link would read as no ledger."""
    try:
        fd = _open_nofollow(path, os.O_RDONLY, **words)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "r") as f:
        return json.load(f)


def _num(value) -> Optional[float]:
    """A finite JSON number, or None; a bool is corruption, not 1.0 ms."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _int_or_none(value) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _entry_median_ms(entry: dict) -> Optional[float]:
    """A row's comparable time in ms, falling back to ``median_us``: a best
    that ignored µs-only rows would name the wrong winner."""
    ms = _num(entry.get("median_ms"))
    if ms is not None:
        return ms
    us = _num(entry.get("median_us"))
    return None if us is None else us / 1000.0


def is_ref_entry(entry: dict) -> bool:
    """A frozen-reference row. Older ref rows say side "original" with a
    ``ref_version_id``, hence both tests."""
    return entry.get("side") == "ref" or bool(entry.get("ref_version_id"))


_is_ref_entry = is_ref_entry


def _from_look(entry: dict) -> bool:
    """A saved state's measure-only run (serve/look_measure.py): never this
    artifact's baseline, best or previous run."""
    return entry.get("measured_from") == "look"


def _bench_stats(bench: dict) -> dict:
    """The mirrored subset of a worker benchmark block; a bad stat is dropped,
    not stored as null. Beside them, ``power``: the compact power summary
    (timing_verdict.power_summary) of a run that asked for power, and ``dithered``: whether
    the time is phase-dithered (with ``on_the_tick``, why not), the TSV's ``timer`` column."""
    out = {}
    for key in _BENCH_STAT_KEYS:
        v = _num(bench.get(key))
        if v is not None:
            out[key] = v
    iters = bench.get("iters")
    if isinstance(iters, int) and not isinstance(iters, bool) and iters > 0:
        out["n"] = iters
    pw = tv.power_summary(bench)
    if pw is not None:
        out["power"] = pw
    # a phase-dithered time is sub-tick and an older one sits on the tick, so a row says which
    # (timing_verdict.across_runs never compares the two silently)
    if bench.get("dithered") is True:
        out["dithered"] = True
    elif isinstance(bench.get("on_the_tick"), str):
        out["dithered"] = False
        out["on_the_tick"] = bench["on_the_tick"][:40]
    return out


def _side_for_patch(patch_id) -> str:
    """The side of a run of this artifact: patched only when patch_id > 0 ran."""
    pid = _int_or_none(patch_id)
    return "patched" if pid is not None and pid > 0 else "original"


def _timing_keys(payload: dict, bench: dict) -> dict:
    """The L2 policy, phased settings and launch the noise rule matches previous rows on.
    ``phased`` is written only for a phased run, so a row without it reads as unphased
    (timing_verdict.row_subject) and every older row stays a baseline for unphased runs."""
    out = {"l2": tv.l2_of(bench), "launch": tv.launch_key(payload, bench)}
    ph = tv.phased_subject(bench)
    if ph != "off":
        out["phased"] = ph
    params = payload.get("params")

    def recorded(p):
        if not isinstance(p, dict):
            return False
        if p.get("kind") == "buffer":
            count = p.get("count")
            return (isinstance(count, (int, float)) and not isinstance(count, bool)
                    and 0 <= count <= 2 ** 53 - 1 and count == int(count))
        if p.get("kind") == "scalar":
            value = p.get("value")
            return isinstance(value, (str, bool)) or _num(value) is not None
        return False

    if isinstance(params, list) and all(recorded(p) for p in params):
        # launch_key omits empty lists; this lets SOL recognize a known empty
        # workload instead of guessing from an old incomplete record
        out["sol_args_recorded"] = True
    return out


def input_layers_of(launch_from) -> Optional[dict]:
    """Where a launch's work-defining keys came from, ``{args, input, dims}`` each a list
    of layers (``plan``, ``request``, ``launch_spec``, ``default``, ``mixed``), read off
    run's ``launch_from`` (``"request+plan"`` is two layers); None without one."""
    if not isinstance(launch_from, dict):
        return None
    out = {k: str(launch_from[k]).split("+") for k in ("args", "input", "dims")
           if isinstance(launch_from.get(k), str) and launch_from[k]}
    return out or None


def _hint_keys(payload: dict) -> dict:
    """``shape``, ``plan`` (name and hash8) and ``input_layers`` of a run, which the
    same-board hint needs to propose a bench_pair side that times what this run timed;
    {} for a reply that does not say where its launch came from."""
    if not isinstance(payload.get("launch_from"), dict):
        return {}
    lp = payload.get("launch_plan") if isinstance(payload.get("launch_plan"), dict) else {}
    return {"shape": lp.get("shape"),
            "plan": ({"name": lp.get("name"), "hash8": lp.get("hash8")} if lp.get("hash8")
                     else None),
            "input_layers": input_layers_of(payload["launch_from"])}


def _ref_params(payload: dict) -> dict:
    """``payload`` with the reference's own ``params`` when it ran bound by name
    (serve/ref_signature.py); unchanged otherwise."""
    rb, params = payload.get("ref_binding"), payload.get("params")
    if not (isinstance(rb, dict) and rb.get("by") == "name"
            and isinstance(params, list)
            and isinstance(rb.get("current"), list)
            and len(rb["current"]) == len(params)
            and isinstance(rb.get("ref"), list)):
        return payload
    at = {n: i for i, n in enumerate(rb["current"])}
    return dict(payload, params=[params[at[n]] for n in rb["ref"] if n in at])


def _ledger_entries_from_run(payload: dict, now: Optional[int] = None) -> list:
    """Pure: a successful /api/sassrun payload -> its ledger rows (0-2).

    Compare: each slot is classified by the bytes it ran. A slot with a
    ``ref_version_id``, or slot 0 beside a ``reference`` block, is "ref";
    others are "patched" when patch_id > 0, else "original". Single run:
    "patched" only when a patch executed.
    """
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return []
    t = int(time.time()) if now is None else int(now)
    run = payload.get("run") if isinstance(payload.get("run"), dict) else {}
    function = payload.get("function")
    g = tv.gpu_of(payload)
    # a wrong result's time is kept, never as a baseline, best or previous run
    from .run_outcome import outcome as _outcome
    # the current build's row stands on its own outputs, as a pair's b row does: a pinned
    # reference failing its [expected] holds the compare's call and fails slot 0's row, not this one
    state = (_outcome(dict(payload, reference=None)) or {}).get("state")
    common = {
        "t": t,
        "function": function if isinstance(function, str) else None,
        "gpu_type": run.get("gpu_type"),
        # the device, not the model: two boards of one model are two GPUs
        "gpu_uuid": g["uuid"], "device_name": g["name"],
        "version_id": run.get("version_id"),
        "run_id": payload.get("run_id"),
        **({"measured_from": run["measured_from"]}
           if run.get("measured_from") else {}),
        "mode": {"compare": "compare", "pair": "pair"}.get(payload.get("mode"), "single"),
    }
    if payload.get("unverified_schedule"):
        common["unverified"] = True
    if payload.get("mode") == "pair":
        return _pair_entries(payload, common)
    common.update(_hint_keys(payload))
    rows = []
    if payload.get("mode") == "compare":
        cubins = (run.get("cubins")
                  if isinstance(run.get("cubins"), dict) else {})
        reference = (payload.get("reference")
                     if isinstance(payload.get("reference"), dict) else None)
        for slot, side in enumerate(("original", "patched")):
            sp = payload.get(side)
            if not isinstance(sp, dict):
                continue
            bench = sp.get("benchmark")
            if not isinstance(bench, dict):
                continue
            entry = dict(common)
            ref_vid = ((cubins.get(side) or {}).get("ref_version_id")
                       if isinstance(cubins.get(side), dict) else None)
            # a missing version id must never let a reference become a baseline
            is_ref = bool(ref_vid) or (reference is not None
                                       and side == "original")
            # slot 0 is timed at its own launch, with its own params when bound by name; the
            # reply's work_key is what the run's own args computed, so a reference slot has none
            src = _ref_params(payload) if slot == 0 else payload
            if is_ref:
                src = dict(src, work_key=None)
            rl = payload.get("ref_launch") if slot == 0 else None
            entry.update(_timing_keys(dict(src, launch=dict(
                (payload.get("launch") or (run.get("launch") or {})), **rl))
                if isinstance(rl, dict) else src, bench), slot=slot)
            if slot == 1 and state is not None:
                entry["outcome"] = state
            elif slot == 0:
                # the reference against its own expected outputs
                ev0 = sp.get("expected_verdict")
                if isinstance(ev0, dict) and ev0.get("pass") is not True:
                    entry["outcome"] = ("fail" if ev0.get("pass") is False
                                        else "unknown")
            entry["cubin_sha256"] = sp.get("cubin_sha256")
            entry["patch_id"] = sp.get("patch_id")
            if is_ref:
                entry["side"] = "ref"
                if not ref_vid:
                    ref_vid = reference.get("version_id")
                if ref_vid:
                    entry["ref_version_id"] = ref_vid
                # the CLI's patch column reads "patch" first
                entry["patch"] = "ref"
            else:
                entry["side"] = _side_for_patch(sp.get("patch_id"))
            entry.update(_bench_stats(bench))
            rows.append(entry)
        withheld = tv.timing_withheld_why(payload)
        if withheld:
            # an ABBA round was withheld: the pooled times are nobody's baseline
            for e in rows:
                e["outcome"] = "timing_withheld"
                e["timing_withheld"] = withheld
        return rows
    bench = payload.get("benchmark")
    if not isinstance(bench, dict):
        return []
    pid = payload.get("patch_id")
    entry = dict(common)
    entry.update(_timing_keys(payload, bench), slot=0)
    if state is not None:
        entry["outcome"] = state
    entry["side"] = _side_for_patch(pid)
    entry["cubin_sha256"] = payload.get("cubin_sha256")
    entry["patch_id"] = pid
    entry.update(_bench_stats(bench))
    withheld = tv.timing_withheld_why(payload)
    if withheld:
        entry["outcome"] = "timing_withheld"
        entry["timing_withheld"] = withheld
    rows.append(entry)
    return rows


def _pair_entries(payload: dict, common: dict) -> list:
    """A bench_pair reply's two rows (docs/SAME_BOARD_COMPARE.md section 6.3), slot 0
    for a and 1 for b. ``side`` is what a single run of that side would say, so the
    readers that group by side (the summaries, the runs join, exp_tree) keep working,
    and ``mode: "pair"`` keeps both rows out of a single run's or a compare's
    ``timing.prev`` (timing_verdict.row_subject)."""
    t = payload.get("timing") if isinstance(payload.get("timing"), dict) else {}
    gpu_type = (payload.get("gpu") or {}).get("gpu_type") \
        if isinstance(payload.get("gpu"), dict) else None
    # b disagreeing with a under outputs "same" is evidence against both sides' outputs,
    # and which side is wrong is not known, so neither row counts whatever each side's own
    # plan said; a side failing its own check fails its own row only
    out_block = payload.get("outputs") if isinstance(payload.get("outputs"), dict) else {}
    pair_bad = (out_block.get("same") if out_block.get("mode") == "same"
                and out_block.get("same") in ("fail", "differ") else None)
    rows = []
    for slot, s in enumerate(tv.PAIR_SIDES):
        sp = payload.get(s)
        if not isinstance(sp, dict) or not isinstance(sp.get("benchmark"), dict):
            continue
        bench = sp["benchmark"]
        e = dict(common, function=sp.get("function"), version_id=sp.get("version_id"),
                 gpu_type=gpu_type)
        e.update(_timing_keys(sp, bench), slot=slot)
        state = (sp.get("outcome") or {}).get("state") \
            if isinstance(sp.get("outcome"), dict) else None
        if state is not None:
            e["outcome"] = state
        if pair_bad is not None and e.get("outcome") in (None,) + tv.COUNTED_STATES:
            e["outcome"] = pair_bad
        e["side"] = _side_for_patch(sp.get("patch_id"))
        e["cubin_sha256"] = sp.get("cubin_sha256")
        e["patch_id"] = sp.get("patch_id")
        if sp.get("measured_from"):
            e["measured_from"] = sp["measured_from"]
        e.update(pair_id=payload.get("run_id"), pair_side=s, shape=sp.get("shape"),
                 plan=sp.get("plan"), input_layers=sp.get("input_layers"))
        vs = (payload.get("vouch") or {}).get(s) if isinstance(payload.get("vouch"), dict) \
            else None
        if isinstance(vs, dict):
            # PAIR_VOUCH: where the side was checked and what that said; a vouch that failed
            # is evidence against the cubin that was timed, so its row counts nowhere
            from .pair_verdict import vouch_words
            words = vouch_words(payload, s)
            e["vouch"] = {"plan": vs.get("plan"), "shape": vs.get("shape"),
                          "state": vs.get("state"), "vouched": bool(vs.get("vouched")),
                          # the structured facts the web UI writes its own line from
                          "mode": payload["vouch"].get("mode"),
                          **{k: vs[k] for k in ("sizes", "timed_sizes", "geometry", "echoed",
                                                "echoes") if k in vs},
                          # whole: bounded by pair_verdict.VOUCH_WORDS_MAX, never cut
                          **({"words": words} if words else {})}
            if vs.get("state") in ("fail", "differ", "error") \
                    and e.get("outcome") in (None,) + tv.COUNTED_STATES:
                e["outcome"] = "fail"
        if s == "b":
            # the call on b's row, so a listing shows it without opening the run
            e.update(pair_call=t.get("call"), pair_delta_pct=_num(t.get("delta_pct")),
                     pair_noise_pct=_num(t.get("noise_pct")),
                     # the pair's own outputs state, so a stored card marks it as the live one
                     pair_outputs=out_block.get("state"))
            if isinstance(t.get("why_codes"), list) and t["why_codes"]:
                e["pair_why_codes"] = list(t["why_codes"])
            if _num(t.get("tail_charge_us")):
                # D8: why a b faster by its fenced mean reads PARITY, so a stored pair says so too
                e["pair_tail_charge_us"] = _num(t["tail_charge_us"])
            if isinstance(t.get("own_launches"), dict):
                # a call judged on every launch, so a stored pair says why and shows the
                # means it is about
                e["pair_own_launches"] = t["own_launches"]
            if _num(t.get("quantum_us")):
                # D8: the verdict's step, so a stored pair on the tick says what it resolves
                e["pair_quantum_us"] = _num(t["quantum_us"])
            if t.get("why_code"):
                e.update(pair_why_code=t["why_code"], pair_why=str(t.get("why") or "")[:300])
        e.update(_bench_stats(bench))
        rows.append(e)
    withheld = tv.timing_withheld_why(payload, tv.PAIR_SIDES)
    if withheld:
        for e in rows:
            e["outcome"] = "timing_withheld"
            e["timing_withheld"] = withheld[:300]
    return rows


def load_bench_ledger(workdir: str, name: str) -> dict:
    """The ledger, or an empty one when absent. Malformed raises ValueError and
    a symlink LedgerRefusal: the read op must not answer "no benchmarks". The
    write path rebuilds a corrupt ledger instead."""
    path = bench_ledger_path(workdir, name)
    try:
        d = _read_ledger_json(path)
    except (OSError, ValueError) as e:
        raise ValueError(f"bench ledger {path} is unreadable: {e}")
    if d is None:
        return {"schema": _LEDGER_SCHEMA, "name": name, "entries": []}
    if not isinstance(d, dict) or not isinstance(d.get("entries"), list):
        raise ValueError(f"bench ledger {path} must be a JSON object with an "
                         "'entries' list")
    return d


@contextlib.contextmanager
def locked_ledger(path: str):
    """Exclusive read-modify-write of one ledger: flock on the ``<path>.lock``
    sidecar (the shared writer's name, so the two exclude each other), then
    rsi_core.io's atomic writer, every open ``O_NOFOLLOW``. Yields the dict; a
    body exception skips the write-back."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    # O_CREAT|O_RDWR, never truncating: truncation is what an attacker wants
    lock_fd = _open_nofollow(path + ".lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        idx = None
        try:
            idx = _read_ledger_json(path)
        except (OSError, ValueError):
                idx = None
        if not isinstance(idx, dict) or not isinstance(idx.get("entries"),
                                                       list):
            idx = {"schema": _LEDGER_SCHEMA, "entries": []}
        yield idx
        # replaces the name: a symlink there is unlinked, never written through; no fsync,
        # because every benchmarked run rewrites it
        atomic_write_json(path, idx, separators=(",", ":"), sort_keys=True, mode=0o644,
                          fsync=False)
    finally:
        os.close(lock_fd)


def _append_entries(workdir: str, name: str, entries: list,
                    before: Optional[list] = None) -> int:
    """Append rows under the lock; returns the new length. ``before`` receives
    the rows as they were before the append, read under the same lock. The cap
    keeps the newest rows. A run's rows go in once: rows of a ``run_id`` the ledger
    already holds are left out, and so are they from ``before``, as when a follow job
    that a restart cut off after its append files the run again."""
    if not entries:
        return 0
    path = bench_ledger_path(workdir, name)
    with locked_ledger(path) as idx:
        if idx.get("schema") != _LEDGER_SCHEMA:
            idx.clear()
            idx.update({"schema": _LEDGER_SCHEMA, "entries": []})
        idx["name"] = name
        new_ids = {e.get("run_id") for e in entries if isinstance(e, dict) and e.get("run_id")}
        filed = {e.get("run_id") for e in idx["entries"]
                 if isinstance(e, dict) and e.get("run_id") in new_ids}
        if before is not None:
            before.extend(e for e in idx["entries"]
                          if isinstance(e, dict) and e.get("run_id") not in filed)
        idx["entries"] = (idx["entries"]
                          + [e for e in entries if not (isinstance(e, dict)
                                                        and e.get("run_id") in filed)]
                          )[-_LEDGER_MAX_ENTRIES:]
        n = len(idx["entries"])
    return n


def _record_bench_run(cfg: _OpConfig, name: str, payload: dict,
                      write: bool = True) -> Optional[dict]:
    """The /api/sassrun hook: append this run's rows (``write``; pending-apply runs
    only read, and a phase-A run's rows wait for its build's verify,
    serve/phase_a_runs.py) and return ``reply.timing``: the compare's
    noise verdict and this run against the previous like-for-like row as it
    was before this run. Advisory: every failure is swallowed."""
    before = None
    try:
        entries = _ledger_entries_from_run(payload)
        # the artifact-dir gate: never makedirs into a planted link
        _dir, err = (_artifact_dir(cfg.workdir, name) if entries
                     else (None, "nothing timed"))
        if err is None and write:
            before = []
            _append_entries(cfg.workdir, name, entries, before=before)
        elif err is None:
            before = [e for e in load_bench_ledger(cfg.workdir, name)["entries"]
                      if isinstance(e, dict)]
    except LedgerRefusal as e:
        # still advisory, but an operator must see a planted link
        print(f"[bench-ledger] {name}: {e}", file=sys.stderr)
        before = None
    except Exception:
        before = None
    try:
        return tv.timing_block(payload, before)
    except Exception as e:
        print(f"[bench-ledger] {name}: timing verdict: {e!r}", file=sys.stderr)
        return None


# the dispatcher refuses any other key; docs live in serve/op_schemas.py
BENCH_LEDGER_KEYS = frozenset({"name", "function", "limit", "gpu_type", "gpu",
                               "since", "side", "format", "vs", "pair"})
BENCH_LEDGER_FORMATS = ("json", "text")
_SIDES = ("original", "patched", "ref")
BENCH_COLUMNS = ("t", "function", "side", "patch", "gpu", "median_us", "cv_pct",
                 "n", "l2", "role", "version", "run_id", "timer")


def _role(e: dict) -> Optional[str]:
    """A compare row's role: slot 0 baseline, slot 1 candidate. ``side`` says
    what the bytes were, which on a ref compare is the new version. A pair's
    rows are "pair a" and "pair b"."""
    if e.get("mode") == "pair":
        return f"pair {e.get('pair_side')}"
    if e.get("mode") != "compare":
        return None
    return {0: "baseline", 1: "candidate"}.get(e.get("slot"))


def _version(e: dict) -> Optional[str]:
    """The version a row timed: the reference's for a reference row."""
    return e.get("ref_version_id") if _is_ref_entry(e) else e.get("version_id")


def _labelled(e: dict) -> dict:
    out = dict(e)
    for k, v in (("role", _role(e)), ("version", _version(e))):
        if v is not None:
            out[k] = v
    return out


def _gpu_key(e: dict) -> str:
    """One GPU's key: device uuid, else model, else an older row's Modal label."""
    if e.get("gpu_uuid"):
        return "uuid:" + str(e["gpu_uuid"])
    if e.get("device_name"):
        return "name:" + str(e["device_name"])
    if e.get("gpu_type"):
        return "type:" + str(e["gpu_type"])
    return "unknown"


def _gpu_label(e: dict) -> str:
    name = str(e.get("device_name") or e.get("gpu_type") or "?")
    name = name[len("NVIDIA "):] if name.startswith("NVIDIA ") else name
    u = str(e.get("gpu_uuid") or "")
    u = u[len("GPU-"):] if u.startswith("GPU-") else u
    return f"{name} [{u[:8]}]" if u else name


def _own_patch(e: dict) -> bool:
    """A patched row that really ran a patch with a time that counts."""
    if e.get("side") != "patched" or _is_ref_entry(e) or _from_look(e) \
            or not tv.row_counts(e):
        return False
    pid = _int_or_none(e.get("patch_id"))
    return pid is not None and pid > 0


def _own_original(e: dict) -> bool:
    """This artifact's unpatched cubin, with a time that counts."""
    return (e.get("side") == "original" and not _is_ref_entry(e)
            and not _from_look(e) and tv.row_counts(e))


def _dither_keys(row: dict) -> dict:
    """A ledger row's dither state, which tv.across_runs reads to refuse a dithered time
    against one on the timer tick."""
    return {k: row[k] for k in ("dithered", "on_the_tick") if k in row}


def _summary(rows: list) -> dict:
    """One (GPU, kernel) group: ``baseline`` (oldest original row), ``best``
    (fastest patch), ``fastest`` (fastest own row, original included) and
    ``best_vs_baseline`` against the oldest original of the same mode, L2
    policy and launch (serve/timing_verdict.py). No call when a row names no
    device or nothing matches."""
    baseline = next((e for e in rows if _own_original(e)), None)

    def fastest(pred):
        best, best_ms = None, None
        for e in rows:
            ms = _entry_median_ms(e)
            if ms is not None and pred(e) and (best_ms is None or ms < best_ms):
                best, best_ms = e, ms
        return best

    best = fastest(_own_patch)
    quick = fastest(lambda e: _own_patch(e) or _own_original(e))
    out = {"baseline": baseline, "best": best, "fastest": quick}
    if best is None:
        return out
    subj = tv.row_subject(best)
    cands = [e for e in rows if _own_original(e) and subj is not None
             and tv.row_subject(e) == subj
             and not tv.launch_differs(e.get("launch"), best.get("launch"))]
    # an original timed as the best was (phase-dithered or on the timer tick) first, so an
    # original from before the dither never hides a like-timed one
    same = [e for e in cands if (e.get("dithered") is True) == (best.get("dithered") is True)]
    base = (same or cands or [None])[0]
    if base is None:
        out["best_vs_baseline"] = {
            "call": None,
            "why": ("the best row predates the rows that record the timing subject"
                    if subj is None else
                    "no original row with the best's mode, L2 policy, launch and inputs")}
        return out
    if not (best.get("gpu_uuid") or best.get("device_name")) or \
            not (base.get("gpu_uuid") or base.get("device_name")):
        out["best_vs_baseline"] = {"call": None,
                                   "why": "a row names no device: the GPUs cannot be matched"}
        return out
    cur = {"median_us": (_entry_median_ms(best) or 0) * 1000.0,
           "cv": best.get("cv"), "iters": best.get("n"), **_dither_keys(best)}
    prev = dict(base, median_us=(_entry_median_ms(base) or 0) * 1000.0)
    g = {"uuid": best.get("gpu_uuid"), "name": best.get("device_name")}
    cur["outcome"] = best.get("outcome")
    v = tv.across_runs(prev, cur, g, best.get("launch"))
    out["best_vs_baseline"] = {k: v.get(k) for k in (
        "run_id", "call", "delta_pct", "noise_pct", "why", "launch_differs", "unchecked",
        "rule", "time")
        if v.get(k) is not None or k == "call"}
    return out


def _vs_row(entries: list, run_id: str) -> Optional[dict]:
    """A run's own timed row: a compare's judged slot 1, else its one row;
    never a reference row."""
    rows = [e for e in entries if isinstance(e, dict) and e.get("run_id") == run_id
            and not _is_ref_entry(e)]
    return next((e for e in rows if e.get("slot") == 1),
                rows[0] if rows else None)


SAME_BOARD = ("one dispatch runs on one GPU: time both kernels in ONE bench_pair (help "
              "{tool: \"bench_pair\"}), which runs them in ABBA rounds on one board")


def _pair_side_of(row: dict) -> dict:
    """The bench_pair side that times what one ledger row timed: its function, patch,
    saved state, named plan and shape, and the grid, block and shared memory it ran
    with, so a launch the run was sent is the launch the pair times."""
    side = {"function": row.get("function")}
    pid = _int_or_none(row.get("patch_id"))
    if pid:
        side["patch_id"] = pid
    if row.get("measured_from") == "look" and row.get("version_id"):
        side["version_id"] = row["version_id"]
    plan = row.get("plan") if isinstance(row.get("plan"), dict) else {}
    if plan.get("name") and plan["name"] != "main":
        side["plan"] = plan["name"]
    if row.get("shape"):
        side["shape"] = row["shape"]
    launch = row.get("launch") if isinstance(row.get("launch"), dict) else {}
    for k in ("grid", "block", "shmem"):
        if launch.get(k) is not None:
            side[k] = launch[k]
    return side


def _same_board(name: str, a: dict, b: dict) -> Tuple[str, Optional[dict]]:
    """``(words, request)``: the same-board hint for two runs on two boards, and the
    bench_pair request that times what they timed. The request is filled only from rows
    that carry their shape, plan and input layers (written since bench_pair) and whose
    args, input and dims all came from the plan, so it never times another shape or other
    inputs than the runs it replaces; otherwise the words say what to add."""
    old = [r for r in (a, b) if not all(k in r for k in ("shape", "plan", "input_layers"))]
    own = sorted({k for r in (a, b) if r not in old
                  for k, layers in (r.get("input_layers") or {}).items()
                  if set(layers) - {"plan", "default"}})
    if not old and not own:
        req = {"name": name, "a": _pair_side_of(a), "b": _pair_side_of(b)}
        gpu_type = b.get("gpu_type") or a.get("gpu_type")
        if gpu_type:
            req["gpu_type"] = gpu_type
        # the request names each plan, not its version: say which ones the runs timed
        ran = ", ".join(f"{s} ran plan {(r.get('plan') or {}).get('name') or 'none'}"
                        + (f"@{r['plan']['hash8']}" if (r.get("plan") or {}).get("hash8")
                           else "")
                        for s, r in (("a", a), ("b", b)))
        return (SAME_BOARD + "; same_board_pair is that call for these two runs while their "
                f"plans are unchanged ({ran}; bench_pair's reply names the plan hash8 each "
                "side ran)", req)
    shown = {"name": name, "a": {"function": a.get("function")},
             "b": {"function": b.get("function")}}
    why = ("these rows predate the shape, plan and input layers a pair side needs, so give "
           "each side its run's shape, plan, patch_id and any args, input or dims that run "
           "was sent" if old else
           f"these runs were given their own {', '.join(own)} (not the plan's), so give each "
           "side what its run was sent")
    return (f"{SAME_BOARD}: bench_pair {json.dumps(shown, separators=(', ', ': '))}; {why}",
            None)


def _ledger_vs(name: str, ledger: dict, vs, t0, data_dir: Optional[str] = None
               ) -> Tuple[int, dict]:
    """``vs: [a, b]``: run b's time against run a's on the across-runs noise
    rule, whatever kernel each timed. Another GPU, launch, L2 policy, timing
    mode or a wrong result answers ``call: null`` with why."""
    if not (isinstance(vs, list) and len(vs) == 2
            and all(isinstance(x, str) and x for x in vs) and vs[0] != vs[1]):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'vs' must be two different run ids [a, b]: "
                              "b's time is judged against a's"}
    rows = []
    for rid in vs:
        if any(isinstance(e, dict) and e.get("pair_id") == rid for e in ledger["entries"]):
            # a pair's two rows share its run id; its own call is judged in one dispatch
            return 409, {"ok": False, "stage": "request", "code": "pair_run",
                         "error": f"run {rid!r} is a bench_pair run: its two sides were "
                                  "judged against each other in one dispatch, and vs "
                                  "judges two separate runs",
                         "hint": f"bench_ledger {{name: \"{name}\", pair: \"{rid}\"}} "
                                 "reads that pair's call"}
        row = _vs_row(ledger["entries"], rid)
        if row is None:
            return 404, {"ok": False, "stage": "request", "code": "not_found",
                         "error": f"run {rid!r} has no timed row in {name!r}'s "
                                  "bench ledger (a run without bench: true, or "
                                  "another artifact's run)"}
        rows.append(row)
    a, b = rows
    side = {k: {"run_id": r.get("run_id"), "function": r.get("function"),
                "patch_id": r.get("patch_id"), "version": _version(r),
                "median_us": (_entry_median_ms(r) or 0) * 1000.0 or None}
            for k, r in (("a", a), ("b", b))}
    why = None
    sa, sb = tv.row_subject(a), tv.row_subject(b)
    if not all(tv.row_counts(r) for r in rows):
        why = "a run's outputs were not correct: its time is no baseline and no win"
    elif sa is None or sb is None:
        why = "a row predates the rows that record the timing mode and L2 policy"
    elif sa["l2"] != sb["l2"]:
        why = f"the runs prepared L2 differently ({sa['l2']} vs {sb['l2']})"
    elif sa.get("phased", "off") != sb.get("phased", "off"):
        why = ("the runs were timed differently: a phased time per launch runs back to back "
               "with the L2 carried over, and phases of other lengths time other work "
               f"(a: {sa.get('phased', 'off')}; b: {sb.get('phased', 'off')})")
    elif sa["mode"] != sb["mode"]:
        why = "one run is a compare, the other a single run"
    if why is not None:
        verdict = {"call": None, "why": why}
    else:
        cur = {"median_us": side["b"]["median_us"], "cv": b.get("cv"),
               "iters": b.get("n"), "outcome": b.get("outcome"), **_dither_keys(b)}
        prev = dict(a, median_us=side["a"]["median_us"])
        g = {"uuid": b.get("gpu_uuid"), "name": b.get("device_name")}
        v = tv.across_runs(prev, cur, g, b.get("launch"), shape_ok=True)
        verdict = {k: v.get(k) for k in (
            "call", "delta_pct", "noise_pct", "why", "launch_differs", "caveat", "gpu",
            "unchecked", "rule", "time") if v.get(k) is not None or k == "call"}
        if v.get("gpu"):
            # separate runs can land on separate boards of one model
            verdict["why"] = (f"the runs were on different GPUs (a: {_gpu_label(a)}, "
                              f"b: {_gpu_label(b)})" if v["gpu"] == "other"
                              else verdict.get("why"))
            verdict["same_board"], pair_req = _same_board(name, a, b)
            if pair_req is not None:
                verdict["same_board_pair"] = pair_req
        elif v.get("launch_differs") and v.get("call") is None and \
                "work" not in v["launch_differs"]:
            verdict["why"] = ("the runs time different work: " + ", ".join(
                k for k in v["launch_differs"] if k not in tv.SHAPE_KEYS)
                + " differ (a grid, block or shared-memory difference alone gets a call)")
    out = {"ok": True, "stage": "done", "name": name,
           "vs": {**side, **verdict}, "elapsed_ms": _ms(t0)}
    if data_dir is None:
        return 200, out
    return 200, lead_with_math_warning(out, *(version_nvcc_flags(data_dir, side[k]["version"])
                                              for k in ("a", "b")))


def _ledger_pair(name: str, ledger: dict, rid, t0, data_dir: Optional[str] = None
                 ) -> Tuple[int, dict]:
    """``pair: run_id``: a stored bench_pair's call and both sides, from its two rows."""
    if not isinstance(rid, str) or not rid:
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'pair' must be a bench_pair run id (rn_...)"}
    rows = [e for e in ledger["entries"] if isinstance(e, dict) and e.get("pair_id") == rid]
    if not rows:
        return 404, {"ok": False, "stage": "request", "code": "not_found",
                     "error": f"run {rid!r} is not a bench_pair run in {name!r}'s bench "
                              "ledger (a single or compare run reads with vs, another "
                              "artifact's pair under its own name)"}
    by = {e.get("pair_side"): e for e in rows}
    b = by.get("b") or {}

    def side(e: Optional[dict]) -> Optional[dict]:
        if e is None:
            return None
        ms = _entry_median_ms(e)
        return {k: v for k, v in (
            ("function", e.get("function")), ("patch_id", e.get("patch_id")),
            ("version", _version(e)), ("shape", e.get("shape")), ("plan", e.get("plan")),
            ("launch", e.get("launch")), ("median_us", None if ms is None else ms * 1000.0),
            # D8: a phase-dithered pair is judged on its means, so a stored card draws them
            ("mean_us", None if _num(e.get("mean_ms")) is None else e["mean_ms"] * 1000.0),
            ("dithered", e.get("dithered")), ("on_the_tick", e.get("on_the_tick")),
            ("cv", e.get("cv")), ("n", e.get("n")), ("outcome", e.get("outcome")),
            ("vouch", e.get("vouch")),      # PAIR_VOUCH
            # the side's power summary and phased subject, so a stored pair's card shows its
            # power and draws it as the live card does
            ("power", e.get("power")), ("phased", e.get("phased")))
            if v is not None}
    pair = {"run_id": rid, "call": b.get("pair_call"),
            **{k: b[f"pair_{k}"] for k in ("delta_pct", "noise_pct", "why_code", "why",
                                           "why_codes", "outputs", "tail_charge_us",
                                           "quantum_us", "own_launches")
               if b.get(f"pair_{k}") is not None},
            "gpu": _gpu_label(b or rows[0]), "l2": (b or rows[0]).get("l2"),
            "a": side(by.get("a")), "b": side(by.get("b"))}
    if (b or rows[0]).get("timing_withheld"):
        pair["timing_withheld"] = (b or rows[0])["timing_withheld"]
    out = {"ok": True, "stage": "done", "name": name, "pair": pair, "elapsed_ms": _ms(t0)}
    if data_dir is None:
        return 200, out
    return 200, lead_with_math_warning(out, *(version_nvcc_flags(data_dir, (pair[k] or {}).get(
        "version")) for k in ("a", "b")))


def _since_epoch(v) -> Optional[float]:
    """``since`` as epoch seconds: a number or an ISO date (UTC when unzoned)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, str) and v:
        import datetime as _dt
        try:
            d = _dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return None
        if d.tzinfo is None:
            d = d.replace(tzinfo=_dt.timezone.utc)
        return d.timestamp()
    return None


def _fmt(v, nd=2) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def _tsv(e: dict) -> str:
    import datetime as _dt
    t = e.get("t")
    ts = (_dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
          if isinstance(t, (int, float)) and not isinstance(t, bool) else "-")
    ms = _entry_median_ms(e)
    cv = _num(e.get("cv"))
    ref = _is_ref_entry(e)
    patch = "ref" if ref else e.get("patch") or (
        e.get("patch_id") if e.get("patch_id") is not None else "-")
    side = "ref" if ref else e.get("side") or "-"
    if e.get("outcome") and e["outcome"] not in ("pass", "identical"):
        side += f"({e['outcome']})"
    cells = (ts, e.get("function") or "-", side, patch, _gpu_label(e),
             _fmt(None if ms is None else ms * 1000.0), _fmt(None if cv is None else cv * 100, 1),
             e.get("n") if e.get("n") is not None else "-", e.get("l2") or "-",
             _role(e) or "-", _version(e) or "-", e.get("run_id") or "-",
             # dithered: sub-tick; tick: on the timer tick; -: a row from before the dither
             {True: "dithered", False: "tick"}.get(e.get("dithered"), "-"))
    return "\t".join(str(c) for c in cells)


def _summary_line(g: dict) -> str:
    def cell(e):
        if e is None:
            return "none"
        ms = _entry_median_ms(e)
        pid = e.get("patch_id")
        return (f"{_fmt(None if ms is None else ms * 1000.0)} us (p{pid if pid is not None else '?'}"
                f", {e.get('run_id') or '-'})")
    v = g.get("best_vs_baseline") or {}
    verdict = ""
    if v:
        verdict = (f": {v['call']} {_fmt(v.get('delta_pct'), 1)} % (noise {_fmt(v.get('noise_pct'), 1)} %)"
                   if v.get("call") else f": no call ({v.get('why')})")
    # "original", not "baseline": a compare's baseline role is the ref there
    return (f"# {g['label']} {g.get('function') or '?'}: {g['rows']} rows; original {cell(g['baseline'])}; best patch "
            f"{cell(g['best'])}{verdict}; fastest {cell(g['fastest'])}")


def _op_bench_ledger(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/bench_ledger {name, function?, limit?, gpu_type?, gpu?,
    since?, side?, format?} -> the artifact's benchmark history (``vs: [a, b]``
    judges two runs instead, and ``pair: run_id`` reads one bench_pair's call) (the newest
    ``limit`` rows of the filtered set, oldest first) and, PER GPU (the
    device uuid, else the model, else the Modal label of an older row), a
    summary per (GPU, kernel): the BASELINE (the oldest original-side row),
    the BEST (the fastest patch row), the FASTEST (the fastest own row, the
    original included) and ``best_vs_baseline``, the across-runs noise
    verdict against the original of the same mode, L2 policy and launch
    (serve/timing_verdict.py).  A median from another GPU or kernel is no
    baseline, so no summary mixes them; the top-level ``baseline`` /
    ``best`` / ``fastest`` are the group of the newest filtered row, named
    by ``gpu`` and ``group_function``.  Each summary is None until its
    run happens; none is ever synthesized.

    Reference rows stay in ``entries`` because they are real measurements,
    but no summary uses them: another version is not this artifact's
    baseline, and beating it is not "best".  A "patched" row that recorded
    patch 0 is excluded for the same reason.

    Hermetic: it reads one JSON file under the workdir."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr

    def bad(msg):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": msg}
    function = body.get("function")
    if function is not None and (not isinstance(function, str)
                                 or not function):
        return 400, {"ok": False, "stage": "request",
                     "error": "'function' must be a non-empty kernel name "
                              "(the ledger filter) or absent"}
    limit = body.get("limit", _LEDGER_MAX_ENTRIES)
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= _LEDGER_MAX_ENTRIES:
        return bad(f"'limit' must be an int 1..{_LEDGER_MAX_ENTRIES}: the newest rows")
    for k in ("gpu_type", "gpu"):
        if body.get(k) is not None and (not isinstance(body[k], str) or not body[k]):
            return bad(f"'{k}' must be a non-empty string or absent")
    since = None
    if body.get("since") is not None:
        since = _since_epoch(body["since"])
        if since is None:
            return bad("'since' must be epoch seconds or an ISO date "
                       "(2026-09-30 or 2026-09-30T19:00:00Z)")
    side = body.get("side")
    if side is not None and side not in _SIDES:
        return bad(f"'side' must be one of {list(_SIDES)} or absent")
    fmt = body.get("format", "json")
    if fmt not in BENCH_LEDGER_FORMATS:
        return bad(f"'format' must be one of {list(BENCH_LEDGER_FORMATS)}")
    if _find_cubin(cfg, name) is None:
        # same refusal as every cubin-bound op: a typo is not "no benchmarks yet"
        return _no_cubin_refusal(name, cfg)
    try:
        ledger = load_bench_ledger(cfg.workdir, name)
    except LedgerRefusal as e:
        return 500, {"ok": False, "stage": "bench-ledger", "name": name,
                     "error": str(e)}
    except ValueError as e:
        return 500, {"ok": False, "stage": "bench-ledger", "name": name,
                     "error": f"{e} — delete the file to start a fresh "
                              "ledger (benchmarks are never re-derivable, so "
                              "this server will not silently discard it)"}
    if body.get("vs") is not None and body.get("pair") is not None:
        return bad("'vs' judges two separate runs and 'pair' reads one bench_pair run: "
                   "send one of them")
    if body.get("vs") is not None:
        return _ledger_vs(name, ledger, body["vs"], t0, cfg.data_dir)
    if body.get("pair") is not None:
        return _ledger_pair(name, ledger, body["pair"], t0, cfg.data_dir)
    gpu = (body.get("gpu") or "").lower()
    gpu = gpu[len("gpu-"):] if gpu.startswith("gpu-") else gpu
    if body.get("gpu") is not None and not gpu:
        return bad("'gpu' names no device: a uuid (prefix) or a model substring")

    def keep(e):
        if function is not None and e.get("function") != function:
            return False
        if body.get("gpu_type") is not None and e.get("gpu_type") != body["gpu_type"]:
            return False
        if gpu:
            u = str(e.get("gpu_uuid") or "").lower()
            u = u[len("gpu-"):] if u.startswith("gpu-") else u
            if not (u.startswith(gpu) or gpu in str(e.get("device_name") or "").lower()):
                return False
        if since is not None and not (_num(e.get("t")) is not None and e["t"] >= since):
            return False
        return side is None or (("ref" if _is_ref_entry(e) else e.get("side")) == side)
    entries = [e for e in ledger["entries"] if isinstance(e, dict) and keep(e)]
    # one group per (GPU, kernel): another GPU's or kernel's median is no baseline
    groups: dict = {}
    for e in entries:
        groups.setdefault((_gpu_key(e), e.get("function")), []).append(e)
    per_gpu = []
    for (key, func), rows in groups.items():
        g = {"gpu": key, "function": func, "label": _gpu_label(rows[-1]),
             "rows": len(rows), "gpu_type": rows[-1].get("gpu_type"), **_summary(rows)}
        g["_t"] = max((_num(e.get("t")) or 0) for e in rows)
        per_gpu.append(g)
    per_gpu.sort(key=lambda g: -g.pop("_t"))
    top = per_gpu[0] if per_gpu else {}
    shown = entries[-limit:]
    out = {"ok": True, "stage": "done", "name": name, "function": function,
           "total": len(entries), "count": len(shown),
           "gpu": top.get("gpu"), "group_function": top.get("function"),
           "baseline": top.get("baseline"),
           "best": top.get("best"), "fastest": top.get("fastest"),
           "per_gpu": per_gpu, "time": tv.TIME_BASIS,
           "max_entries": _LEDGER_MAX_ENTRIES}
    if top.get("best_vs_baseline"):
        out["best_vs_baseline"] = top["best_vs_baseline"]
    if fmt == "text":
        legend = (f"# bench_ledger {name}: the newest {len(shown)} of {len(entries)} rows, "
                  "oldest first; GPU-event time per launch, medians in us; a side "
                  "of side(outcome) failed or was not judged: never a baseline or a best; "
                  "side original = this artifact's unpatched build, ref = the pinned "
                  "reference; role = a compare's baseline or candidate, or a pair's a "
                  "or b (bench_ledger {pair} reads its call). "
                  "Tab-separated: " + " ".join(BENCH_COLUMNS))
        out["text"] = "\n".join([legend] + [_summary_line(g) for g in per_gpu]
                                 + [_tsv(e) for e in shown])
        # the text carries rows and summaries; trimmed objects stay for branching
        for g in per_gpu:
            for k in ("baseline", "best", "fastest"):
                g[k] = _brief(g[k])
        for k in ("baseline", "best", "fastest"):
            out[k] = _brief(out[k])
    else:
        out["entries"] = [_labelled(e) for e in shown]
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _brief(e: Optional[dict]) -> Optional[dict]:
    if e is None:
        return None
    ms = _entry_median_ms(e)
    return {k: v for k, v in (("run_id", e.get("run_id")), ("t", e.get("t")),
                              ("side", e.get("side")), ("patch_id", e.get("patch_id")),
                              ("median_us", None if ms is None else ms * 1000.0),
                              ("cv", e.get("cv")), ("n", e.get("n")))
            if v is not None}
