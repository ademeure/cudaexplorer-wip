"""Bounded GPU result handoff through the task-store volume (run_harness: a per-call ephemeral
volume, read through its API).

A Modal container with ``block_network`` or ``restrict_modal_access`` cannot upload a return to
Modal's blob storage, and Modal uploads one there past its inline limit: 8 KiB, whole return
included, for a spawned call, and 2 MiB for a SYNC call, which the router makes whenever the GPU
app is of its own build (_gpu_client._start_call). The router sends a SYNC call's budget with it
(the GPU method's ``reply_budget``, SYNC_SPILL_BUDGET_BYTES); a call without one has
SPILL_BUDGET_BYTES. A reply within its budget goes inline and writes nothing. Past it, large
strings become
``kbox/result-ref@1`` references, and when those alone exceed the cap one
``kbox/result-manifest@1`` names them. The server validates every advertised size before reading a
body, checks bytes and SHA-256, and runs the whole-batch acceptance callback before deleting
anything; a failure leaves results for retry and the returns/ collector cleans up. A producer that
cannot spill returns a small explicit failure. TrustedGpu, which has ``block_network`` alone,
spills too (its blob upload failed in a dev run on 2026-12-13, in the Modal client's own
connection), and commits the task store before its reply leaves (_modal_committer._spill_reply),
since a warm container has no exit commit after each call; a commit that keeps failing or
outlasts its wait lets the reply leave without it. A router that does not mount the task store
(a local Mode C server) reads the files through the volume's API. Imports without Modal or
torch."""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import queue
import re
import stat
import sys
import threading
import time
import zlib
from typing import Callable, Optional

from ._mcp_setting import setting as _setting
from .returns_store import NAME_RE as _NAME_RE
from .volume_gate import GATE, VolumeBusy

REF_KIND = "kbox/result-ref@1"
MANIFEST_KIND = "kbox/result-manifest@1"
ERROR_KIND = "kbox/result-spill-error@1"
INLINE_KIND = "kbox/result-inline-zlib@1"
_INLINE_MAX_BYTES = 8192
# A SYNC call's inline limit, modal._utils.blob_utils.MAX_OBJECT_SIZE_BYTES (2 MiB in modal 1.5.4 and
# 1.5.5); its spill budget keeps a margin below it for the serializer's framing.
SYNC_INLINE_MAX_BYTES = 2 * 1024 * 1024
SYNC_SPILL_BUDGET_BYTES = SYNC_INLINE_MAX_BYTES - 64 * 1024
_INLINE_EXPANDED_MAX = 128 * 1024
_MAX_MANIFEST_BYTES = 128 * 1024
_MAX_ITEMS = 64
# Result-string bytes one spawned call's batch may return inline, all strings together.
SPILL_BUDGET_BYTES = int(os.environ.get("KBOX_RESULT_SPILL_BYTES", "7600"))
_PER_ENTRY_OVERHEAD = 16
# The container commits on exit, which can land after the result (under a second, live). Router
# side: the KBOX_RESULT_SPILL_WAIT_S settings row; a bad value warns.
RESOLVE_WAIT_S = _setting("result_spill_wait_s", 30.0)
_RETURNS_SUBDIR = "returns"
_MAX_SPILLED_BYTES = 256 * 1024 * 1024
# HarnessGpuEvaluator's per-call ``modal.Volume.ephemeral()``, created per dispatch by the router;
# never the task store, never shared.
HARNESS_SPILL_ROOT = "/var/kbox-harness-spill"
COMMIT_ERROR = "the per-call spill volume commit failed"
# Outstanding run_harness spill readers per process (an abandoned stalled one keeps its slot); full
# means READERS_BUSY at once. KBOX_HARNESS_SPILL_READERS.
SPILL_READERS = _setting("harness_spill_readers", 4)
_READER_SLOTS = threading.BoundedSemaphore(SPILL_READERS)
READERS_BUSY = ("the router is busy reading other spilled harness results "
                "(KBOX_HARNESS_SPILL_READERS); retry the run")
# A router that reads the task store through its API (a local Mode C server: VolumeReader with
# task_store=True) has reader slots of its own, one per batch from its first read to the end of
# its last (_BatchSlot); full means TASK_STORE_BUSY at once. There are 4, the default of
# KBOX_MCP_GPU_CONCURRENCY, and the count does not follow that setting. A batch whose read stalls
# keeps its slot until that volume call returns, so four stalled reads refuse every spilled Mode C
# reply until one returns or the router restarts. Each batch reads its files
# TASK_STORE_READ_THREADS at a time: one volume read takes about 0.5 to 0.9 s, so a full batch, a
# manifest and then 64 files in 8 rounds, takes about 8 s of the 30 s wait, where one file at a
# time would take more than the whole wait.
TASK_STORE_READERS = 4
TASK_STORE_READ_THREADS = 8
_TASK_STORE_READER_SLOTS = threading.BoundedSemaphore(TASK_STORE_READERS)
TASK_STORE_BUSY = "the router is busy reading other spilled GPU results; retry the run"
# Such a router removes an accepted batch's files on one worker thread (_remove_queued), which
# takes them in turn from a queue of at most REMOVALS_MAX files, so a stalled removal never holds
# a batch or starts more threads. A file it has no room for, or cannot remove, stays on the volume
# for eviction (no sooner than returns_store.TRANSPORT_KEEP_S after its write) and the returns
# sweep, as a rejected batch's files do.
REMOVALS_MAX = 1024
_removals: "queue.Queue" = queue.Queue(maxsize=REMOVALS_MAX)
_remover = None
_remover_lock = threading.Lock()


def _root() -> str:
    from .one_off_eval import _FILE_INPUT_DEFAULT_ROOT, _FILE_INPUT_ROOT_ENV
    return os.environ.get(_FILE_INPUT_ROOT_ENV) or _FILE_INPUT_DEFAULT_ROOT


def parse_ref(s) -> Optional[dict]:
    """The ref dict if ``s`` is a result reference, else None (refs are a few hundred bytes)."""
    if not isinstance(s, str) or len(s) > 1024 or "kbox/result-ref@" not in s:
        return None
    try:
        d = json.loads(s)
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    kind = d.get("kind")
    if isinstance(kind, str) and kind.startswith("kbox/result-ref@") and kind != REF_KIND:
        raise RuntimeError(f"unsupported result reference version: {kind}")
    return d if kind == REF_KIND else None


def _write_spilled(raw: bytes, base: str) -> Optional[str]:
    """Write one result to ``returns/`` -> its reference, or None with a stderr line. The file is
    a reply's transport, named so (returns_store.TRANSPORT_RE) that every writer on the volume
    keeps it from eviction until its router has had time to read it (TRANSPORT_KEEP_S)."""
    from .returns_store import write_return
    try:
        return json.dumps({"kind": REF_KIND, **write_return(raw, base, transport=True)})
    except OSError as exc:
        print(f"[result_spill] could not spill a {len(raw)}-byte result: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return None


def _serialized_size(value) -> int:
    # Modal's serializer when installed; stdlib pickle sizes plain records the same locally.
    try:
        from modal._serialization import serialize
    except ImportError:
        return len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
    return len(serialize(value))


def _utf8_size(value: str) -> int:
    # Count without building a second large string.
    return sum(len(value[i:i + 65536].encode("utf-8"))
               for i in range(0, len(value), 65536))


def spill_results(results: list, *, root: Optional[str] = None,
                  budget: Optional[int] = None):
    """Spill the largest strings first; a manifest bounds the final envelope. ``budget`` is a
    target (``_limits``) and cannot relax Modal's hard cap; what cannot fit becomes a small
    explicit error, and the files the spill wrote before it failed are removed, since no reply
    names them. The spill is one call of the returns store, so no spilled string evicts
    another."""
    from .returns_store import scope
    with scope():
        return _spill_results(results, root=root, budget=budget)


def _sizes(results: list) -> list:
    return [(_utf8_size(r) if isinstance(r, str) else 0) + _PER_ENTRY_OVERHEAD for r in results]


def _limits(budget=None) -> tuple:
    """(the inline budget, Modal's hard cap) for a call's ``budget``: a budget past a spawned
    call's 8 KiB cap is a SYNC call's (the router sends one only with a SYNC call), held to
    SYNC_SPILL_BUDGET_BYTES under the 2 MiB cap. None, or anything but a positive int, is a
    spawned call's SPILL_BUDGET_BYTES, held under 8 KiB whatever KBOX_RESULT_SPILL_BYTES says."""
    valid = isinstance(budget, int) and not isinstance(budget, bool) and budget > 0
    if valid and budget > _INLINE_MAX_BYTES:
        return min(budget, SYNC_SPILL_BUDGET_BYTES), SYNC_INLINE_MAX_BYTES
    return min(int(budget if valid else SPILL_BUDGET_BYTES), _INLINE_MAX_BYTES), _INLINE_MAX_BYTES


def would_spill(results, *, budget=None) -> bool:
    """Whether ``spill_results(results, budget=budget)`` would write anything: a batch of strings
    and nulls past the inline budget. A batch it refuses whole writes nothing."""
    if not isinstance(results, list) or len(results) > _MAX_ITEMS \
            or any(r is not None and not isinstance(r, str) for r in results):
        return False
    budget, _cap = _limits(budget)
    # the serialized size only for a batch small enough that the sum says nothing
    return sum(_sizes(results)) > budget or _serialized_size(results) > budget


def inline_zlib(results: list) -> dict | None:
    """Try one bounded compression on a warm run_cubin reply that would otherwise spill.
    JSON contains no literal NUL, so a separator preserves each string byte for byte."""
    if not 0 < len(results) <= _MAX_ITEMS or not all(type(r) is str for r in results):
        return None
    if sum(map(len, results)) > _INLINE_EXPANDED_MAX \
            or any(not r.isascii() or "\0" in r for r in results):
        return None
    raw = "\0".join(results).encode("ascii")
    if len(raw) > _INLINE_EXPANDED_MAX:
        return None
    reply = {"kind": INLINE_KIND, "data": zlib.compress(raw, level=1)}
    if _serialized_size(reply) <= _limits()[0]:     # a spawned call's budget
        return reply
    return None


def unpack_inline_zlib(reply: dict) -> list[str]:
    """Decode a negotiated compressed reply. Never interpret its strings as volume references."""
    data = reply.get("data")
    if set(reply) != {"kind", "data"} or reply.get("kind") != INLINE_KIND or type(data) is not bytes \
            or len(data) > _INLINE_MAX_BYTES or _serialized_size(reply) > _INLINE_MAX_BYTES:
        raise ValueError("invalid compressed GPU reply")
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data, _INLINE_EXPANDED_MAX + 1)
    except zlib.error as exc:
        raise ValueError("invalid compressed GPU reply") from exc
    if len(raw) > _INLINE_EXPANDED_MAX or not decoder.eof or decoder.unused_data \
            or raw.count(b"\0") >= _MAX_ITEMS:
        raise ValueError("oversized or incomplete compressed GPU reply")
    strings = raw.decode("ascii").split("\0")
    if any(parse_ref(r) is not None for r in strings):
        raise ValueError("compressed GPU reply contained a volume reference")
    return strings


def _spill_results(results: list, *, root: Optional[str], budget):
    if not isinstance(results, list) or len(results) > _MAX_ITEMS:
        return {"kind": ERROR_KIND, "error": f"result batch must contain at most {_MAX_ITEMS} items"}
    if any(r is not None and not isinstance(r, str) for r in results):
        return {"kind": ERROR_KIND, "error": "result batch entries must be strings or null"}
    budget, cap = _limits(budget)
    base = root or _root()
    written = []                            # this spill's files, removed if it fails

    def failed(error: str) -> dict:
        # a spilled reply's file is kept from eviction for a while, so one that no reply names
        # would hold its room from a retry
        from .returns_store import withdraw
        withdraw(written, base)
        return {"kind": ERROR_KIND, "error": error[:400]}
    out = list(results)
    sizes = _sizes(results)
    total = sum(sizes)
    order = sorted((i for i, r in enumerate(results) if isinstance(r, str)),
                   key=lambda i: sizes[i], reverse=True)
    for i in order:
        if total <= budget and _serialized_size(out) <= budget:
            break
        try:
            ref = _write_spilled(results[i].encode("utf-8"), base)
        except ValueError as exc:
            return failed(str(exc))
        if ref is None:
            continue
        written.append(json.loads(ref)["file"])
        out[i] = ref
        new_size = len(ref.encode("utf-8")) + _PER_ENTRY_OVERHEAD
        total += new_size - sizes[i]
        sizes[i] = new_size
    # Within the cap the list goes as it is. A spawned call's 8 KiB cap kept its total under the
    # manifest's 128 KiB too; a SYNC call's inline list may be larger, since it needs no manifest.
    if _serialized_size(out) <= cap:
        return out
    # 64 references alone exceed 8 KiB: the manifest keeps the ordered list on the volume behind
    # one reference. A dict, so an old resolver cannot mistake it for a one-result list.
    try:
        if total > _MAX_MANIFEST_BYTES:
            raise ValueError("task-store volume could not retain the oversized result")
        raw = json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode()
        if len(raw) > _MAX_MANIFEST_BYTES:
            raise ValueError("result manifest exceeds its byte limit")
        ref = _write_spilled(raw, base)
        if ref is None:
            raise ValueError("task-store volume could not retain the result manifest")
        written.append(json.loads(ref)["file"])
        envelope = {**json.loads(ref), "kind": MANIFEST_KIND, "items": len(out)}
        if _serialized_size(envelope) > cap:
            raise ValueError("result manifest reference exceeds the transport limit")
        return envelope
    except (TypeError, ValueError) as exc:
        return failed(str(exc))


def mark_spill_end(out, epoch: float, split: Optional[dict] = None,
                   cap: Optional[int] = None):
    """A warm container's spilled reply ``out`` with ``spill_end_epoch`` set to ``epoch`` on its
    manifest or on its first reference: when its spill and the commit after it ended, which the
    router takes as the function's end (_gpu_client._dispatch_batch), because the spilled results
    were stamped before them. ``split`` (seconds by part, _modal_committer._spill_reply) goes
    beside it as ``spill_split`` when the reply has room for both, else the end alone. A reply the
    mark would push past its call's inline ``cap`` (``_limits``; None is a spawned call's), by
    its serialized size as spill_results judged it, goes as it was."""
    if cap is None:
        cap = _INLINE_MAX_BYTES
    marks = [{"spill_end_epoch": round(epoch, 4)}]
    if split:
        marks.insert(0, {**marks[0], "spill_split": dict(split)})
    if isinstance(out, dict):
        if out.get("kind") != MANIFEST_KIND:
            return out
        return next((m for m in ({**out, **mark} for mark in marks)
                     if _serialized_size(m) <= cap), out)
    if not isinstance(out, list):
        return out
    for i, item in enumerate(out):
        ref = parse_ref(item)
        if ref is not None:
            for mark in marks:
                marked = list(out)
                marked[i] = json.dumps({**ref, **mark})
                # still a reference (parse_ref reads one of at most 1 KiB), and within the cap
                if parse_ref(marked[i]) is not None and _serialized_size(marked) <= cap:
                    return marked
            return out
    return out


def _mark(reply, key):
    """What ``mark_spill_end`` put under ``key`` on a raw reply's manifest or first reference, or
    None (a reference of another version, which resolving refuses, counts as none)."""
    try:
        if isinstance(reply, dict) and reply.get("kind") == MANIFEST_KIND:
            return reply.get(key)
        if isinstance(reply, list):
            return next((ref.get(key) for ref in map(parse_ref, reply) if ref is not None), None)
    except RuntimeError:
        pass
    return None


def _finite(value) -> Optional[float]:
    """``value`` as a float when it is a finite real number, else None: a bool is not one, nor an
    integer too large for a float (whose conversion raises OverflowError)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def spill_end_epoch(reply) -> Optional[float]:
    """The ``spill_end_epoch`` that ``mark_spill_end`` put on a raw reply, or None."""
    return _finite(_mark(reply, "spill_end_epoch"))


#: the parts of a warm spill's time that ``mark_spill_end`` may carry, in seconds
SPILL_SPLIT_KEYS = ("hold_s", "write_s", "commit_s")


def spill_split(reply) -> Optional[dict]:
    """The ``spill_split`` that ``mark_spill_end`` put on a raw reply, beside its end -> the known
    parts as finite seconds of zero or more, or None when there is none or a part is not one."""
    value = _mark(reply, "spill_split")
    if not isinstance(value, dict):
        return None
    out = {key: _finite(value.get(key)) for key in SPILL_SPLIT_KEYS}
    return out if all(v is not None and v >= 0 for v in out.values()) else None


def resolve_results(results: list | dict, *, root: Optional[str] = None,
                    reload_hook: Optional[Callable[[], None]] = None,
                    wait_s: Optional[float] = None,
                    delete: bool = True,
                    max_item_bytes: Optional[int] = None,
                    max_total_bytes: Optional[int] = None,
                    accept: Optional[Callable[[list], None]] = None,
                    cleanup_hook: Optional[Callable[[int], None]] = None,
                    reader: Optional[Callable[[str, int], Optional[bytes]]] = None,
                    abort: Optional[Callable[[], None]] = None) -> list:
    """Resolve a legacy list or manifest without consuming rejected data.

    Per-item and aggregate UTF-8 limits apply before body reads; deletion only after
    ``accept`` (which may parse the whole list) returns, never with ``delete=False``. A batch
    that read nothing from the volume never enters the task-store gate. Every accepted batch
    gives ``cleanup_hook`` the removed count (its rate-limited sweep runs on that traffic too),
    and a hook that raises, a busy volume included, leaves the accepted batch as it is, with one
    stderr line. One ``wait_s`` deadline plus ``abort()`` bound the whole resolution, whose
    wait for a spilled file to show calls ``abort()`` before each look. ``reader``
    (:func:`volume_reader`) replaces the filesystem: ``root`` is unused, and a batch with
    something to read holds one reader slot from its first read to the end of its last
    (``_BatchSlot``), where an inline batch takes none. Only the task store's reader
    (``task_store=True``) deletes what it read, through the volume's API on the one removal
    worker (``_queue_removals``), and it reads a batch's files several at once on reader slots of
    its own (TASK_STORE_READ_THREADS)."""
    base = root or _root()
    task_store = getattr(reader, "task_store", False)
    item_cap = _MAX_SPILLED_BYTES if max_item_bytes is None else max_item_bytes
    total_cap = _MAX_SPILLED_BYTES if max_total_bytes is None else max_total_bytes
    for label, cap in (("item", item_cap), ("total", total_cap)):
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            raise ValueError(f"result {label} byte limit must be a nonnegative integer")
    w = RESOLVE_WAIT_S if wait_s is None else float(wait_s)
    deadline = time.monotonic() + max(0.0, w)
    retained = []
    batch = None                            # reader mode: the batch's _BatchSlot, once it reads

    def check_abort():
        if abort is not None:
            abort()   # raises when the caller was cancelled

    def _late(rel, expected):
        return RuntimeError(
            f"a GPU result was spilled to a volume ({rel}, "
            f"{expected} bytes) but was not read within {w:.0f}s; retry the run")

    def bounded(thunks):
        """Reader mode: the reads run on daemon threads holding one reader slot, under the
        deadline and the caller's cancel: one thread in turn for a per-call volume, whose
        references posted code may forge, and TASK_STORE_READ_THREADS for the task store. On
        expiry, cancel or error the batch fails at once and its readers are abandoned. The
        batch's one slot is taken at its first call here with something to read, and held to the
        end of its reads; an inline batch takes none."""
        nonlocal batch
        if not thunks:
            return []
        if batch is None:
            batch = _BatchSlot(_TASK_STORE_READER_SLOTS if task_store else _READER_SLOTS,
                               TASK_STORE_BUSY if task_store else READERS_BUSY)
        return _run_bounded(thunks, deadline=deadline, check_abort=check_abort, slots=batch,
                            workers=TASK_STORE_READ_THREADS if task_store else 1,
                            timeout_error=lambda: RuntimeError(
                                f"spilled GPU results were not read within {w:.0f}s; "
                                "retry the run"))

    def gate(rel, expected):
        """Immediately before each volume RPC: a cancelled caller, a passed deadline or a batch
        whose resolution has ended, failed or not, starts nothing. The batch's stop is checked
        last, nearest the call."""
        check_abort()
        if time.monotonic() >= deadline:
            raise _late(rel, expected)
        if batch is not None and batch.stop.is_set():
            raise RuntimeError(f"the batch that named {rel} has ended; its reads stop")

    def reference(d, cap):
        if not isinstance(d, dict):
            raise RuntimeError("invalid result reference")
        rel = str(d.get("file") or "")
        segs = rel.split("/")
        if len(segs) != 2 or segs[0] != _RETURNS_SUBDIR \
                or not _NAME_RE.fullmatch(segs[1]):
            raise RuntimeError(f"result-ref names an invalid path {rel!r}")
        size = d.get("bytes")
        sha = d.get("sha256")
        if (isinstance(size, bool) or not isinstance(size, int) or size < 0
                or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha)):
            raise RuntimeError("result reference requires an integer byte count and SHA-256")
        if size > cap:
            raise ValueError(f"server response too large: {rel} declares {size} bytes, max {cap}")
        return os.path.join(base, _RETURNS_SUBDIR, segs[1]), size

    def read_via(d, cap):
        """Reader mode: the metadata size (None until the commit is visible, retried to the
        deadline) must equal the declared size before anything downloads."""
        _path, expected = reference(d, cap)
        rel = d["file"]
        while True:
            gate(rel, expected)
            size = reader.size(rel)
            if size is not None:
                if size != expected:
                    raise RuntimeError(
                        f"spilled result {rel} is {size} bytes, its reference "
                        f"declares {expected}")
                gate(rel, expected)
                raw = reader.fetch(rel, expected)
                if time.monotonic() > deadline:   # a read that ends late is refused
                    raise _late(rel, expected)
                break
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        # ASCII keeps the decoded str at one byte per char (one non-BMP char stores it at four).
        if not raw.isascii():
            raise RuntimeError(f"spilled result {rel} is not ASCII JSON")
        got = hashlib.sha256(raw).hexdigest()
        if got != d.get("sha256") or len(raw) != expected:
            raise RuntimeError(
                f"spilled result {rel} does not match its reference "
                f"({len(raw)} bytes/{got[:16]} vs {expected}/"
                f"{str(d.get('sha256'))[:16]})")
        retained.append(rel)
        return raw.decode("utf-8")

    def read(d, cap):
        if reader is not None:
            return read_via(d, cap)
        path, expected = reference(d, cap)
        rel = d["file"]
        reloaded_once = False

        def visible():
            # each look inside the task-store gate, and each reload outside it (volume_gate.py)
            with GATE.inside():
                return os.path.isfile(path)
        while not visible():
            check_abort()                   # a cancelled caller frees its GPU slot now
            if reload_hook is not None:
                try:
                    reload_hook()
                except VolumeBusy:
                    raise                   # the refusal keeps its name
                except Exception as exc:  # noqa: BLE001
                    print(f"[result_spill] volume reload failed: "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr,
                          flush=True)
                reloaded_once = True
            if visible() or time.monotonic() >= deadline:
                break
            time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))
        if not visible():
            raise RuntimeError(
                f"a GPU result was spilled to the task-store volume "
                f"({rel}, {d.get('bytes')} bytes) but is not visible here "
                f"after {w:.0f}s" + ("" if reloaded_once else
                                     " (no volume reload hook)") +
                " — the container's commit did not land; retry the run")
        with GATE.inside():
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(fd, "rb") as fh:
                info = os.fstat(fh.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size != expected:
                    raise RuntimeError(f"spilled result {rel} does not match its declared size")
                raw = fh.read(expected + 1)  # bound a concurrent growth too
        # ASCII, checked before decoding as in read_via.
        if not raw.isascii():
            raise RuntimeError(f"spilled result {rel} is not ASCII JSON")
        got = hashlib.sha256(raw).hexdigest()
        if got != d.get("sha256") or len(raw) != expected:
            raise RuntimeError(
                f"spilled result {rel} does not match its reference "
                f"({len(raw)} bytes/{got[:16]} vs {d.get('bytes')}/"
                f"{str(d.get('sha256'))[:16]})")
        retained.append(path)
        return raw.decode("utf-8")

    spilled = False  # did anything come from the volume
    try:
        if isinstance(results, dict):
            if results.get("kind") == ERROR_KIND:
                raise RuntimeError(
                    f"GPU result spill failed: {results.get('error', 'unknown error')}")
            if results.get("kind") != MANIFEST_KIND:
                raise RuntimeError("unsupported GPU result envelope")
            count = results.get("items")
            if isinstance(count, bool) or not isinstance(count, int) \
                    or not 0 <= count <= _MAX_ITEMS:
                raise RuntimeError("invalid result manifest item count")
            manifest = results
            spilled = True
            if reader is not None:
                [body] = bounded([lambda: read(manifest, _MAX_MANIFEST_BYTES)])
            else:
                body = read(manifest, _MAX_MANIFEST_BYTES)
            results = json.loads(body)
            if not isinstance(results, list) or len(results) != count:
                raise RuntimeError("result manifest item count does not match")
        if not isinstance(results, list) or len(results) > _MAX_ITEMS:
            raise RuntimeError(f"GPU result batch must be a list of at most {_MAX_ITEMS} items")
        refs = []
        total = 0
        # Validate every advertised size before reading any body, so a later bad entry
        # leaves the earlier ones for retry.
        for i, value in enumerate(results):
            ref = parse_ref(value)
            if ref is not None:
                _, size = reference(ref, item_cap)
                refs.append((i, ref))
            else:
                if isinstance(value, str):
                    size = _utf8_size(value)
                elif isinstance(value, bytes):
                    size = len(value)
                elif value is None:
                    size = 0
                else:
                    raise RuntimeError(f"GPU result item {i} must be a string or null")
                if size > item_cap:
                    raise ValueError(
                        f"server response too large: item {i} has {size} bytes, max {item_cap}")
            total += size
            if total > total_cap:
                raise ValueError(
                    f"server response batch too large: {total} bytes, max {total_cap}")
        out = list(results)
        spilled = spilled or bool(refs)
        if reader is not None:
            bodies = bounded([(lambda r=ref: read(r, item_cap)) for _i, ref in refs])
            for (i, _ref), body in zip(refs, bodies):
                out[i] = body
            # A cancel that arrived with the last read stops acceptance too. The deadline was
            # checked when the last body arrived (_run_bounded), and an inline batch read nothing,
            # so neither waits on a clock here.
            check_abort()
        else:
            for i, ref in refs:
                out[i] = read(ref, item_cap)
    finally:
        if batch is not None:
            batch.end()                     # its readers start nothing more
    if accept is not None:
        accept(out)  # full parse/validation must succeed before any deletion
    removed = 0
    if delete and reader is not None:
        if task_store and retained:
            _queue_removals(reader, retained)
    elif delete and retained:
        with GATE.inside():
            for path in retained:
                try:
                    os.unlink(path)
                    removed += 1
                except OSError:
                    pass
    if cleanup_hook is not None:
        try:
            cleanup_hook(removed)
        except Exception as exc:  # noqa: BLE001 — the batch is accepted; cleanup is best effort
            _say(f"[result_spill] cleanup after an accepted batch failed: "
                 f"{type(exc).__name__}: {exc}")
    return out


# run_harness: HarnessGpuEvaluator runs posted Python, so it never shares a volume: a fresh
# ephemeral volume per dispatch, mounted at HARNESS_SPILL_ROOT, committed explicitly once something
# spilled, and read back through the volume API.

def _spilled_anything(out) -> bool:
    if isinstance(out, dict):
        return out.get("kind") == MANIFEST_KIND
    return isinstance(out, list) and any(parse_ref(x) is not None for x in out)


def commit_spill(out, volume):
    """Container side: commit ``volume`` when ``out`` references a spilled file. A failed
    commit, or a spill without a volume, becomes a small explicit error."""
    if not _spilled_anything(out):
        return out
    if volume is None:
        return {"kind": ERROR_KIND,
                "error": "result exceeds its call's inline budget and no per-call "
                         "spill volume was passed (deploy the router and the "
                         "GPU classes together)"}
    try:
        volume.commit()
    except Exception as exc:  # noqa: BLE001
        return {"kind": ERROR_KIND,
                "error": f"{COMMIT_ERROR}: {type(exc).__name__}: {exc}"[:400]}
    return out


def _queue_removals(reader, rels: list) -> None:
    """Hand the files the task store's reader read, once their batch is accepted, to the one
    removal worker, and return at once: neither a stalled volume call nor many batches can hold
    the router or start more threads. A file the queue has no room for stays on the volume, as
    the module says of REMOVALS_MAX."""
    global _remover
    for queued, rel in enumerate(rels):
        try:
            _removals.put_nowait((reader, rel))
        except queue.Full:
            _say(f"[result_spill] the task store's removal queue is full; {len(rels) - queued} "
                 "accepted file(s) stay for eviction")
            break
    with _remover_lock:
        if _remover is not None and _remover.is_alive():
            return
        thread = threading.Thread(target=_remove_queued, daemon=True, name="kbox-spill-remove")
        try:
            thread.start()
        except RuntimeError:                # no thread to spare: the next batch starts it
            return
        _remover = thread


def _remove_queued() -> None:
    """The removal worker: each queued file in turn, for the life of the process. Nothing a
    removal raises ends it, nor does a stderr line that cannot be written."""
    while True:
        reader, rel = _removals.get()
        try:
            reader.remove(rel)
        except BaseException as exc:  # noqa: BLE001 - the file stays, as a rejected batch's does
            _say(f"[result_spill] could not remove {rel} from the task store "
                 f"({type(exc).__name__}); it stays for eviction")


def _say(line: str) -> None:
    """A stderr line about cleanup after an accepted batch. One that cannot be written (a closed
    or broken stderr) is dropped, so it never fails the batch or ends the removal worker."""
    try:
        print(line, file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass


class _BatchSlot:
    """One resolution's reader slot (resolve_results in reader mode): taken from ``slots`` without
    waiting at the batch's first read (full: ``busy``), never for a batch with nothing to read,
    and held through every reading phase, the manifest's and the bodies', so a batch once
    admitted is never refused half way. It stands in
    for the semaphore in ``_run_bounded``: each phase joins it, and leaves when its last thread
    ends. The semaphore's slot goes back once the resolution has ended (``end``) and so has every
    thread it started, so a stalled read keeps it. ``stop`` is set when the resolution ends,
    failed or not, and from then on its readers start no further volume call."""

    def __init__(self, slots: threading.Semaphore, busy: str):
        if not slots.acquire(blocking=False):
            raise RuntimeError(busy)
        self._slots = slots
        self._users = 1                     # the resolution itself, until end()
        self._lock = threading.Lock()
        self.stop = threading.Event()

    def acquire(self, blocking: bool = False) -> bool:
        with self._lock:
            self._users += 1
        return True

    def release(self) -> None:
        with self._lock:
            self._users -= 1
            last = self._users == 0
        if last:
            self._slots.release()

    def end(self) -> None:
        self.stop.set()
        self.release()


def _run_bounded(thunks: list, *, deadline: float, check_abort: Callable[[], None],
                 timeout_error: Callable[[], Exception],
                 slots=None, workers: int = 1, busy: str = READERS_BUSY) -> list:
    """Run ``thunks`` on up to ``workers`` daemon threads, each taking the next in turn -> their
    results in order; fail the set at ``deadline``, on the first error or when ``check_abort``
    raises. One of ``slots`` (a semaphore, or a batch's ``_BatchSlot``) is taken for the set
    without waiting (full: ``busy``) and given back when its last thread ends. A stalled read is
    abandoned, never awaited, and each thread holds at most its own body. Nothing here waits
    past ``deadline``."""
    if not thunks:
        return []
    if slots is not None and not slots.acquire(blocking=False):
        raise RuntimeError(busy)
    handoff = queue.SimpleQueue()
    todo = queue.SimpleQueue()
    for item in enumerate(thunks):
        todo.put(item)
    stop = threading.Event()
    count = min(workers, len(thunks))
    running = [count]                       # threads not ended yet, under ``lock``
    lock = threading.Lock()

    def ended(n: int = 1) -> None:
        with lock:
            running[0] -= n
            last = running[0] == 0
        if last and slots is not None:
            slots.release()

    def worker():
        try:
            while not stop.is_set():
                try:
                    i, thunk = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    value = thunk()
                except BaseException as exc:  # noqa: BLE001 — handed to the caller
                    handoff.put((i, None, exc))
                    return
                if stop.is_set():
                    return
                handoff.put((i, value, None))
                del value
        finally:
            ended()

    threads = []
    results = [None] * len(thunks)
    got = 0
    try:
        for k in range(count):
            thread = threading.Thread(target=worker, daemon=True, name="kbox-spill-read")
            try:
                thread.start()
            except BaseException as exc:
                ended(count - k)            # the threads that never started
                if not threads or not isinstance(exc, RuntimeError):
                    raise
                break                       # out of threads: the ones running read the rest
            threads.append(thread)
        while got < len(thunks):
            check_abort()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise timeout_error()
            try:
                i, value, exc = handoff.get(timeout=min(0.1, remaining))
            except queue.Empty:
                continue
            if exc is not None:
                raise exc
            results[i] = value
            got += 1
        check_abort()                       # a cancel that came with the last body
        if time.monotonic() > deadline:     # finished, but too late
            raise timeout_error()
        join_by = min(time.monotonic() + 0.5, deadline)
        for thread in threads:              # their slot is free for the next read
            thread.join(timeout=max(0.0, join_by - time.monotonic()))
        return results
    finally:
        stop.set()


def _volume_file_size(volume, rel: str) -> Optional[int]:
    """The committed size of exactly ``rel`` from volume metadata, or None if not there yet.
    Reads at most two entries, so a planted directory cannot make the router list a huge tree."""
    entries = []
    try:
        for entry in volume.iterdir(rel, recursive=False):
            entries.append(entry)
            if len(entries) > 1:
                break
    except FileNotFoundError:
        return None
    except Exception as exc:
        if type(exc).__name__ == "NotFoundError":   # modal.exception
            return None
        raise
    if not entries:
        return None
    if len(entries) != 1:
        raise RuntimeError(f"spilled result {rel} is not a single file")
    entry = entries[0]
    kind = getattr(getattr(entry, "type", None), "name", None)
    path = str(getattr(entry, "path", "")).lstrip("/")
    # A directory planted under the name lists its children.
    if path not in (rel, rel.rsplit("/", 1)[-1]) or kind != "FILE":
        raise RuntimeError(f"spilled result {rel} is not a regular file")
    size = getattr(entry, "size", None)
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise RuntimeError(f"spilled result {rel} has no valid size")
    return size


class VolumeReader:
    """Router side: ``resolve_results(reader=VolumeReader(vol))`` over a volume's API: a
    per-call volume's (run_harness), or the task store's on a router that does not mount it
    (``task_store``: its files go once the batch is accepted, and a batch's files are read
    several at once). The committed metadata size must equal the declared one before
    :meth:`fetch`, which stops past it. Residual (SPEC_KERNELBOX): Modal's ``read_file``
    prefetches 8 MiB blocks, so a file grown after the return can pull one window before the
    check stops it; the reader limits bound the total."""

    def __init__(self, volume, *, task_store: bool = False):
        self.volume = volume
        self.task_store = task_store

    def remove(self, rel: str) -> None:
        self.volume.remove_file(rel)

    def size(self, rel: str) -> Optional[int]:
        return _volume_file_size(self.volume, rel)

    def fetch(self, rel: str, expected: int) -> bytes:
        out = bytearray()
        try:
            for chunk in self.volume.read_file(rel):
                out += chunk
                if len(out) > expected:
                    raise RuntimeError(
                        f"spilled result {rel} is larger than its declared {expected} bytes")
        except FileNotFoundError as exc:
            raise RuntimeError(f"spilled result {rel} vanished after its size check") from exc
        return bytes(out)


def volume_reader(volume, *, task_store: bool = False) -> VolumeReader:
    return VolumeReader(volume, task_store=task_store)


# What the server advertises (server_status.capabilities.result_spill): a server without spilling
# fails the first batch past 8 KiB, so the capability is derived here from the GPU methods of the
# classes that cannot upload a large return and that really call ``spill_results``, never
# hardcoded.

def _package_source(name: str) -> str:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name),
              encoding="utf-8") as fh:
        return fh.read()


def _sandbox_source() -> str:
    return _package_source("modal_sandbox.py")


def _names_spill(node, calls=("spill_results",)) -> bool:
    """True when the body calls one of ``calls``; an import is not the mechanism."""
    import ast
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        fn = sub.func
        if isinstance(fn, ast.Name) and fn.id in calls:
            return True
        if isinstance(fn, ast.Attribute) and fn.attr in calls:
            return True
    return False


def _spill_calls() -> tuple:
    """The calls that spill a GPU method's reply: spill_results, and the warm class's
    ``_spill_reply`` (_modal_committer.py) only while its own body calls spill_results."""
    import ast
    try:
        tree = ast.parse(_package_source("_modal_committer.py"))
    except (OSError, SyntaxError):
        return ("spill_results",)
    warm = any(isinstance(fn, ast.FunctionDef) and fn.name == "_spill_reply" and _names_spill(fn)
               for fn in tree.body)
    return ("spill_results", "_spill_reply") if warm else ("spill_results",)


def _cannot_upload_returns(cls_node) -> bool:
    """True when the decorator sets ``block_network=True`` or ``restrict_modal_access=True``:
    either keeps the container from uploading a return past 8 KiB to Modal's blob storage."""
    import ast
    for dec in cls_node.decorator_list:
        for kw in getattr(dec, "keywords", ()):
            if (kw.arg in ("block_network", "restrict_modal_access")
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True):
                return True
    return False


def spilling_gpu_methods(source: Optional[str] = None) -> frozenset:
    """``{"Class.method", ...}`` for every GPU method of a class that cannot upload a large return
    (``_cannot_upload_returns``) and returns through :func:`spill_results`, itself or through
    the warm class's ``_spill_reply`` (``_spill_calls``); empty when the mechanism is gone.
    ``source`` overrides the modal_sandbox source (tests' positive control)."""
    import ast
    if not callable(globals().get("spill_results")):
        return frozenset()
    try:
        tree = ast.parse(_sandbox_source() if source is None else source)
    except (OSError, SyntaxError):
        return frozenset()
    calls = _spill_calls()
    out = set()
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef) or not _cannot_upload_returns(cls):
            continue
        for fn in cls.body:
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and _names_spill(fn, calls):
                out.add(f"{cls.name}.{fn.name}")
    return frozenset(out)
