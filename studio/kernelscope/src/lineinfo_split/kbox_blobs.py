"""Blobs on KernelBox's task-store volume: staging them (stage_blob, stage_blob_behind and deferred_staging,
which holds the uploads behind a dispatch), paging them home (fetch_blob, fetch_blob_to and fetch_blobs on
sessions of their own), deleting them, and the input transform's echo check every run_cubin item crosses.
kbox_client.py re-exports every name here.

Tests patch names on kbox_client.py, so the code here reads each name a test patches (among them
``inline_only``, ``call_throttled``, the stage and fetch functions and the ``time`` module) through
:func:`_kc` when it runs.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import re
import threading
from typing import List, Optional

from rsi_core import forksafe, io as _rio, mcp as _mcp, wire as _wire
from rsi_core.mcp import KboxMcpError

from . import operation_budget as budget_clock
from .kbox_answers import _pinned_boundary, _start_daemon
from .kbox_policy import _BEHIND_LANE, _inline_off


def _kc():
    """kbox_client.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import kbox_client
    return kbox_client


# raw bytes per stage_blob chunk: base64 stays under the server's 1.7M per-call cap
_STAGE_CHUNK_RAW = 1_200_000
# KernelBox's refusals of a chunk while its partial uploads are full: one client may have only a few
# begun at once, and all clients' together hold at most its staging limit (its tools/blobs.py
# _check_partial_room). This client's own other uploads fill them (a stage_blob_behind thread per
# blob, and every serve lane that goes as this client), and they end within seconds, so the chunk
# waits for room and goes again, as the refusal asks, rather than failing the run. An upload of this
# client's that stopped mid-way leaves a partial KernelBox lets go first once it has been idle a
# minute (its tools/blobs.py _OWN_PARTIAL_IDLE_S), well inside this wait.
_PARTIALS_FULL_RE = re.compile(r"this client has \d+ partial uploads begun|"
                               r"partial uploads on this KernelBox hold \d+ bytes")
# the longest one upload sleeps waiting for that room, all its chunks together (s), inside the
# operation's own budget
_PARTIALS_WAIT_S = 120.0
_staged_lock = forksafe.fresh(threading.Lock())
_staged: dict = forksafe.fresh({})            # _staged_key -> (path, monotonic at)
# a staged blob is re-confirmed after an hour with one stage_blob_status call, which
# refreshes the server's LRU and catches an eviction
_STAGED_MEMO_TTL_S = 3600.0
_FETCH_CHUNK = 4 * 1024 * 1024
# background uploads in flight, per _staged_key: a synchronous stage_blob of the same sha
# waits on it rather than racing the server's partial file
_stage_inflight: dict = forksafe.fresh({})    # _staged_key -> threading.Event
_behind_pending: set = forksafe.fresh(set())  # _staged_key with a stage-behind thread running


def _staged_key(sha: str) -> tuple:
    """(url, client id, sha): KernelBox keeps each client's staged blobs apart (its
    staging_owner.py), so a serve that sends each person as their own client (X-Kbox-Client,
    principal.kbox_client_id) knows a blob staged only for the client that staged it."""
    return (_mcp.resolve_boundary()[0], _mcp.client_id(), sha)


# Inside deferred_staging() stage-behind uploads queue until the block ends, so they do
# not share the one MCP session with this dispatch's submit and polls
# (docs/KTIME_PLAN.md 3a).
_deferred_uploads: "contextvars.ContextVar[Optional[list]]" = \
    contextvars.ContextVar("kbox_deferred_uploads", default=None)


@contextlib.contextmanager
def deferred_staging():
    """Hold every stage-behind upload started in this block until it ends (nested blocks
    join the outermost), exception or not."""
    if _deferred_uploads.get() is not None:
        yield
        return
    queue: list = []
    token = _deferred_uploads.set(queue)
    try:
        yield
    finally:
        _deferred_uploads.reset(token)
        for start in queue:
            try:
                start()
            except Exception:
                pass


# inside _recording_staged_blobs() every blob this thread stages is kept by sha, so the
# sweep can re-stage an evicted blob from the same bytes
_blob_recorder: "contextvars.ContextVar[Optional[dict]]" = \
    contextvars.ContextVar("kbox_blob_recorder", default=None)


# past this many recorded bytes a blob is kept by sha alone (sweep seeds can be gigabytes)
_RECORD_MAX_BYTES = 512 << 20


class _BlobRecord(dict):
    """``{sha256: bytes | None}``: None = staged past the byte cap."""
    def __init__(self):
        super().__init__()
        self.total = 0
        self.staged_sizes = {}


@contextlib.contextmanager
def _recording_staged_blobs():
    """Yield ``{sha256: bytes or None}`` of every blob this thread stages in the block."""
    rec = _BlobRecord()
    token = _blob_recorder.set(rec)
    try:
        yield rec
    finally:
        _blob_recorder.reset(token)


def _record_blob(data, sha: str) -> None:
    rec = _blob_recorder.get()
    if rec is None or rec.get(sha) is not None:
        return
    if isinstance(rec, _BlobRecord):
        rec.staged_sizes[sha] = len(data)
    if getattr(rec, "total", 0) + len(data) > _kc()._RECORD_MAX_BYTES:
        rec[sha] = None
        return
    rec[sha] = bytes(data)
    if isinstance(rec, _BlobRecord):
        rec.total += len(data)


def check_staging_capacity(items: list) -> None:
    """Refuse a batch whose actual file references cannot coexist on this boundary."""
    rec = _blob_recorder.get()
    if not isinstance(rec, _BlobRecord) or not rec.staged_sizes:
        return
    policy = _kc()._caps_peek().get("blob_store_policy")
    cap = policy.get("staging_max_bytes") if isinstance(policy, dict) else None
    if type(cap) is not int or cap <= 0 or sum(rec.staged_sizes.values()) <= cap:
        return
    # The recorder covers the whole sweep. Only this batch needs to fit
    # together. A staged cubin might now be inline, and the same data may
    # seed many buffers or be reused by many points.
    pending = list(items)
    required = set()
    while pending:
        part = pending.pop()
        if isinstance(part, dict):
            sha = part.get("sha256")
            if (isinstance(sha, str) and sha in rec.staged_sizes
                    and part.get("file") == f"staging/blob-{sha}.bin"):
                required.add(sha)
            pending.extend(part.values())
        elif isinstance(part, (tuple, list)):
            pending.extend(part)
    total = sum(rec.staged_sizes[k] for k in required)
    if total > cap:
        raise KboxMcpError("staging_capacity",
                           f"The batch needs at least {total:,} distinct staged bytes. "
                           f"KernelBox holds {cap:,} bytes across all clients. Nothing was sent to a GPU.",
                           hint="Split the batch by shared input or reduce the staged data.")


def _note_cubin(data, sha: str) -> None:
    """A staged cubin's SM, which the phase dither reads when the items carry only its sha
    (bench_dither.sm_of_items); anything but a cubin is passed over."""
    from . import bench_dither
    bench_dither.note_cubin(sha, data)


def stage_blob_behind(data: bytes, *, sha256: Optional[str] = None) -> Optional[str]:
    """The memoized path when this content is known staged, else None and the upload
    starts on a deduped daemon thread for the next caller, sparing this dispatch the 1-2 s
    first touch. Where nothing is staged (:func:`inline_only`): always None, so the bytes ride inline."""
    if _kc().inline_only():
        return None
    sha = sha256 or hashlib.sha256(data).hexdigest()
    _record_blob(data, sha)
    _note_cubin(data, sha)
    key = _staged_key(sha)
    with _staged_lock:
        hit = _staged.get(key)
        if hit is not None and _kc().time.monotonic() - hit[1] < _STAGED_MEMO_TTL_S:
            return hit[0]
        if key in _stage_inflight or key in _behind_pending:
            return None
        _behind_pending.add(key)
    # pin the boundary: the op worker re-selects per op, and a late upload must not land on
    # the next op's server
    pinned = _pinned_boundary()

    def _upload():
        try:
            with _mcp.using(pinned), _mcp.session_lane(_BEHIND_LANE):
                path = _kc().stage_blob(data, sha256=sha)
            with _staged_lock:            # a patched stage_blob may not write the memo
                _staged[key] = (path, _kc().time.monotonic())
        except Exception:
            pass
        finally:
            with _staged_lock:
                _behind_pending.discard(key)
    # in a copy of the caller's context, so the upload goes as the client its key names
    thread = threading.Thread(target=contextvars.copy_context().run, args=(_upload,),
                              daemon=True, name=f"stage-behind-{sha[:12]}")

    def _start():
        try:
            thread.start()
        except RuntimeError:              # no thread: a later call may try again
            with _staged_lock:
                _behind_pending.discard(key)
    queue = _deferred_uploads.get()
    if queue is not None:
        queue.append(_start)
    else:
        _start()
    return None


def drop_returns_behind(returns, *, in_context: bool = False) -> None:
    """Delete volume returns nobody will page home (``[(path, bytes)]``) on a daemon thread:
    a one-byte tail ``fetch_blob`` with ``delete_after`` each. A failure leaves the blob to
    the server's returns TTL. Where nothing is staged (:func:`inline_only`) no run asks for volume
    returns, so there are none to drop. ``in_context``: the thread runs in a copy of the caller's
    context, so it deletes as the client that paged them (a serve's follow job, whose client is
    the run's, not the process's)."""
    if _kc().inline_only():
        return
    todo = [(str(p), int(n)) for p, n in returns
            if isinstance(p, str) and p.startswith("returns/")]
    if not todo:
        return
    pinned = _pinned_boundary()

    def _drop():
        for path, n in todo:
            try:
                with _mcp.using(pinned), _mcp.session_lane(_BEHIND_LANE):
                    _kc()._call_blob("fetch_blob", {
                        "path": path, "offset": max(0, n - 1),
                        "max_bytes": 1, "delete_after": True, "wait_s": 0.0})
            except Exception:
                pass
    target = contextvars.copy_context().run if in_context else None
    _start_daemon("drop-returns", (lambda: target(_drop)) if target else _drop)


def forget_staged(sha256: Optional[str] = None) -> None:
    """Drop the staged memo for one sha, or all: the server's store is an LRU cache, so a
    missing staged file means the memo is stale."""
    with _staged_lock:
        if sha256 is None:
            _staged.clear()
        else:
            for k in [k for k in _staged if k[-1] == sha256]:
                _staged.pop(k, None)


def stage_blob(data: bytes, *, sha256: Optional[str] = None,
               timeout_s: Optional[float] = None) -> str:
    """Upload ``data`` once (content-addressed) to the server's task-store volume and return
    the path a run_cubin seed names; a known-staged sha costs one status call at most.
    Raises :class:`KboxMcpError` (``mcp-tool``) on a refusal, and where nothing is staged
    (:func:`inline_only`) always, before anything is sent or remembered."""
    if _kc().inline_only():
        raise _inline_off("Blob staging", "the bytes ride inline in the request instead")
    sha = sha256 or hashlib.sha256(data).hexdigest()
    _record_blob(data, sha)
    _note_cubin(data, sha)
    key = _staged_key(sha)
    while True:
        with _staged_lock:
            hit = _staged.get(key)
            if hit is not None and \
                    _kc().time.monotonic() - hit[1] < _STAGED_MEMO_TTL_S:
                return hit[0]
            ev = _stage_inflight.get(key)
            if ev is None:
                _stage_inflight[key] = threading.Event()
                break
        # another thread uploads this content: wait (within the request's budget), re-check
        ev.wait(timeout=budget_clock.left(120.0))
    try:
        return _kc()._stage_blob_upload(data, sha, key, timeout_s)
    finally:
        with _staged_lock:
            ev2 = _stage_inflight.pop(key, None)
        if ev2 is not None:
            ev2.set()


_SHARED_RE = re.compile(r"staging/share-[0-9a-f]{32}/blob-([0-9a-f]{64})\.bin")


def share_blob(sha256: str, *, timeout_s: Optional[float] = None) -> str:
    """A path to a blob this client staged that another client may run on or fetch: KernelBox's
    share_blob copies it to a name that is the copy's capability (KernelBox's staged blobs are
    each client's own). The name is unguessable but stable, an HMAC of KernelBox's
    store secret, this client's key and the sha256, so every share of one blob gives the same
    path, which cannot be revoked while this client keeps sharing it. Raises
    :class:`KboxMcpError` (``mcp-tool``) on a refusal or an answer that is not that blob's shared
    path."""
    res = _kc()._call_blob("share_blob", {"sha256": sha256}, timeout_s=timeout_s)
    path = res.get("file") if isinstance(res, dict) else None
    m = _SHARED_RE.fullmatch(path) if isinstance(path, str) else None
    if m is None or m.group(1) != sha256:
        raise KboxMcpError("mcp-tool", f"share_blob answered {str(path)[:120]!r}, not a shared "
                                       f"path of blob {sha256[:16]}…")
    if res.get("committed") is False:
        # as a stage: a copy the volume never committed is invisible to the GPU container
        raise KboxMcpError("mcp-tool", "share_blob made the copy but could not commit it to the "
                                       f"volume ({res.get('commit_error') or 'no reason given'})")
    return path


def _stage_blob_upload(data: bytes, sha: str, key, timeout_s) -> str:
    st = _kc()._call_blob("stage_blob_status", {"sha256": sha}, timeout_s=timeout_s)
    if not st.get("enabled"):
        raise KboxMcpError("mcp-tool", "the server has no staging store "
                           "(task-store volume not mounted)",
                           hint="redeploy kernelbox with a task store")
    if st.get("staged") and st.get("path"):
        path = str(st["path"])
    else:
        total = len(data)
        off = 0
        res = None
        restarted = False
        waited, pause = 0.0, 0.25             # while KernelBox's partial uploads are full
        while off < total:
            chunk = data[off:off + _STAGE_CHUNK_RAW]
            try:
                res = _kc()._call_blob("stage_blob", {
                    "sha256": sha, "total_bytes": total, "offset": off,
                    "data_b64": _wire.encode_bytes(chunk)},
                    timeout_s=timeout_s)
            except KboxMcpError as e:
                # two requests of this client staging one content share its partial (each
                # client has its own); the loser restarts once, by when the winner has usually
                # published it
                if "does not continue the partial" in str(e) and not restarted:
                    restarted = True
                    st2 = _kc()._call_blob("stage_blob_status", {"sha256": sha}, timeout_s=timeout_s)
                    if st2.get("staged") and st2.get("path"):
                        res = {"staged": True, "path": st2["path"]}
                        break
                    off = 0
                    continue
                if _PARTIALS_FULL_RE.search(str(e)):
                    waited += pause
                    if waited > _PARTIALS_WAIT_S or budget_clock.left(pause) < pause:
                        raise
                    budget_clock.sleep(pause)
                    pause = min(2 * pause, 2.0)
                    continue
                raise
            pause = 0.25                      # waited counts on: its bound is the whole upload's
            off += len(chunk)
        if not isinstance(res, dict) or not res.get("staged") \
                or not res.get("path"):
            raise KboxMcpError("mcp-tool", "stage_blob did not publish the "
                               f"blob: {res!r}")
        if res.get("committed") is False:
            raise KboxMcpError("mcp-tool", "stage_blob wrote the blob but "
                               "the volume commit failed — a GPU container "
                               "would not see it ("
                               f"{res.get('commit_error') or 'the server gave no reason'})",
                               hint="retry; if it persists the volume is full or unreachable")
        path = str(res["path"])
    with _staged_lock:
        _staged[key] = (path, _kc().time.monotonic())
    return path


def _call_blob(tool: str, args: dict, *, timeout_s=None) -> dict:
    """``call`` for the blob tools: a 64 MiB pack group is ~40 chunk calls."""
    return _kc().call_throttled(tool, args, timeout_s=timeout_s)


def fetch_blob(path: str, *, sha256: Optional[str] = None,
               delete_after: bool = False,
               timeout_s: Optional[float] = None,
               wait_s: Optional[float] = None) -> bytes:
    """Page a blob home in <= 4 MiB chunks, checking the whole's sha256 when given.
    ``delete_after`` removes a returns/ blob once read. ``wait_s``: how long the server may
    wait for an uncommitted returns/ blob (its default 20 s; 0 for an old blob). Raises
    :class:`KboxMcpError` on a refusal or a hash mismatch, and where nothing is staged
    (:func:`inline_only`) always."""
    out = bytearray()
    _kc()._page_blob(path, out.extend, sha256=sha256, delete_after=delete_after, timeout_s=timeout_s,
               wait_s=wait_s)
    return bytes(out)


def fetch_blob_to(path: str, dest: str, *, sha256: Optional[str] = None,
                  timeout_s: Optional[float] = None) -> int:
    """Page a blob home into file ``dest`` as :func:`fetch_blob` does, one chunk in memory at a time -> its bytes.
    It is written through rsi_core.io's atomic writer, renamed into place once whole and checked against
    ``sha256``, so ``dest`` holds the whole blob or nothing. The blob stays at KernelBox (:func:`delete_blob`
    deletes it)."""
    # a run's outputs are the person's data: readable by the serve's user alone
    with _rio.atomic_open(dest, mode=0o600) as f:
        return _kc()._page_blob(path, f.write, sha256=sha256, timeout_s=timeout_s)


def _inline_read_off() -> KboxMcpError:
    return _inline_off("Reading a file from KernelBox's volume",
                       "results come back inline in the run's reply")


def _page_blob(path: str, sink, *, sha256: Optional[str] = None, delete_after: bool = False,
               timeout_s: Optional[float] = None, wait_s: Optional[float] = None) -> int:
    """Page blob ``path`` home in <= 4 MiB chunks, each to ``sink(chunk)`` -> its bytes; raises
    :class:`KboxMcpError` on a refusal, where nothing is staged (:func:`inline_only`), or when the whole does
    not hash to ``sha256``."""
    if _kc().inline_only():
        raise _inline_read_off()
    h = hashlib.sha256()
    off = 0
    while True:
        args = {"path": path, "offset": off, "max_bytes": _kc()._FETCH_CHUNK,
                "delete_after": bool(delete_after)}
        if wait_s is not None:
            args["wait_s"] = float(wait_s)
        r = _kc()._call_blob("fetch_blob", args, timeout_s=timeout_s)
        data = r.get("data_b64")
        if not isinstance(data, str):
            raise KboxMcpError("mcp-tool", f"fetch_blob returned no data for "
                               f"{path} at offset {off}")
        chunk = _wire.decode_bytes(data, encoding=r.get("encoding"))
        h.update(chunk)
        sink(chunk)
        off += len(chunk)
        if r.get("eof") or not chunk:
            break
    got = h.hexdigest()
    if sha256 is not None and got != sha256.lower():
        raise KboxMcpError("mcp-tool", f"{path}: paged {off} bytes with "
                           f"sha256 {got[:16]}…, expected {sha256[:16]}… — "
                           "the blob changed or the page loop lost a chunk")
    return off


def delete_blob(path: str, nbytes: int) -> None:
    """Delete returns/ blob ``path`` of ``nbytes`` bytes from KernelBox's volume, once its data is
    home: fetch_blob's empty last page with ``delete_after``, which pages nothing. Raises
    :class:`KboxMcpError` on a refusal; a blob already gone refuses too."""
    if _kc().inline_only():
        raise _inline_off("Deleting a file from KernelBox's volume",
                          "results come back inline in the run's reply")
    _kc()._call_blob("fetch_blob", {"path": path, "offset": int(nbytes), "max_bytes": 1,
                              "delete_after": True, "wait_s": 0.0})


PAGE_LANES = 4


def fetch_blobs(pages, *, delete_after: bool = False, timeout_s: Optional[float] = None) -> dict:
    """``{path: bytes, or the exception its paging raised}`` for ``pages`` (``(path, sha256)``),
    paged at once on up to PAGE_LANES sessions of their own (a session admits one call at a time):
    4 x 4.7 MB took 2.7-3.1 s on one session and 1.3-2.2 s on four opened ones.
    Where nothing is staged (:func:`inline_only`) every path gets fetch_blob's refusal, and no
    session opens."""
    first: dict = {}
    for path, sha in pages:
        first.setdefault(path, sha)
    if _kc().inline_only():
        return {path: _inline_read_off() for path in first}
    todo = list(first.items())
    out: dict = {}
    lock = threading.Lock()
    pinned = _pinned_boundary()      # the caller's selection, as stage_blob_behind

    def lane(k: int) -> None:
        with _mcp.using(pinned), _mcp.session_lane(f"page{k}"):
            while True:
                with lock:
                    if not todo:
                        return
                    path, sha = todo.pop(0)
                try:
                    got = _kc().fetch_blob(path, sha256=sha, delete_after=delete_after,
                                     timeout_s=timeout_s)
                except BaseException as e:       # noqa: BLE001 - raised where it is read
                    got = e
                with lock:
                    out[path] = got
    started = []
    for k in range(min(PAGE_LANES, len(todo))):
        t = threading.Thread(target=contextvars.copy_context().run, args=(lane, k),
                             daemon=True, name=f"kbox-page{k}")
        try:
            t.start()
        except RuntimeError:                     # thread limit: what is left pages serially
            break
        started.append(t)
    for t in started:
        t.join()
    return out


def _transform_out(items: List[dict], input_transform: Optional[dict]):
    """Ride a canonical input transform into every item's ``inputs`` (lazy import)."""
    if input_transform is None:
        return items
    from .input_transform import stamp_items
    return stamp_items(items, input_transform)[0]


def _asks_for_a_transform(items) -> bool:
    """Does any item carry an input transform?"""
    for item in items:
        ins = item.get("inputs") if isinstance(item, dict) else None
        if isinstance(ins, list) and any(
                isinstance(e, dict) and e.get("transform") is not None
                for e in ins):
            return True
    return False


def _transform_check(results, items, *, tool: str, force: bool = False) -> None:
    """Fail-closed echo verification at the one seam every run_cubin item crosses. An old
    worker ignores a transform and answers ok on untransformed data, so the echo is the
    only reliable signal, never a capability flag. What to expect is read off the items
    themselves. ``force``: the host-applied path, whose worker must report applying
    nothing. Raises."""
    if not (force or _asks_for_a_transform(items)):
        return
    from .input_transform import expected_echo_for_items
    _check_echo(results, expected_echo_for_items(items), tool=tool)


def _check_echo(results, expected: list, *, tool: str) -> None:
    """:func:`_transform_check` against the echoes ``expected`` of the items."""
    from .input_transform import TransformRefusal, verify_echo
    if len(expected) != len(results):
        # a length mismatch must refuse: matching echoes by guesswork lets one through
        raise TransformRefusal(
            f"{tool}: {len(results)} result(s) for {len(expected)} "
            "transform request(s) — refusing to match echoes to items by "
            "guesswork")
    for i, res in enumerate(results):
        verify_echo(res, expected[i], where=f"{tool} item {i}" if len(results) > 1 else tool)


def _transform_echo(items, expect_untransformed: bool):
    """The echoes :func:`_transform_check` expects back of ``items``, or None when they ask for no
    transform and nothing is forced."""
    if not (expect_untransformed or _asks_for_a_transform(items)):
        return None
    from .input_transform import expected_echo_for_items
    return expected_echo_for_items(items)
