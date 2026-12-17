"""What the KernelBox server answers about itself, and the caches that keep its answers: the probe
(server_status and gpu_catalog), the capabilities and the tool list, each cached per endpoint in this
process and, across processes, in one file on disk (cache_dir), and the background refresh and prewarm
behind them. kbox_client.py re-exports every name here.

Tests patch names on kbox_client.py, so the code here reads each name a test patches (the caches and
their times to live, the probe and capability functions, the disk cache's readers and writers, and the
``time`` module), each name kbox_client.py keeps (``_log``), and each name of kbox_policy.py and
kbox_blobs.py, which import this module, through :func:`_kc` when it runs.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import stat
import threading
from typing import Any, Optional, Tuple

from rsi_core import forksafe, io as _rio, mcp as _mcp, serve_mode as _serve_mode
from rsi_core.mcp import KboxMcpError

from . import kbox_caps, operation_budget as budget_clock, saved_endpoint
from .kbox_shapes import (LOCALITY_KEY, STORELESS_KEY, _caps_of, _is_timeout, _server_version, _valid_catalog,
                          status_caps_error)


def _kc():
    """kbox_client.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import kbox_client
    return kbox_client


# the transport's down-memo window, so a probe's cache and the memo agree
_PROBE_CACHE_TTL_S = _mcp.DOWN_MEMO_S


def _flag(name: str, default: bool) -> bool:
    return _mcp.parse_env_flag(os.environ.get(name), default, empty_false=True)


def _pinned_boundary() -> str:
    """Return the thread's selected boundary name or the unnamed sentinel for background threads."""
    return _mcp.selected_boundary() or _mcp.UNNAMED


def _start_daemon(name: str, target, *, args=(), on_error=None) -> bool:
    """Start a daemon thread, invoking ``on_error`` if the runtime refuses new threads."""
    try:
        threading.Thread(target=target, args=args, daemon=True, name=name).start()
        return True
    except Exception:                       # noqa: BLE001 — optional background work
        if on_error is not None:
            on_error()
        return False


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            obj = json.load(f)
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


_probe_lock = forksafe.fresh(threading.Lock())
_probe_cache: dict = forksafe.fresh(kbox_caps.ResettableDict({"at": 0.0, "result": None, "url": None, "agent": None}))
# bumped by every forget: an answer taken under an older generation is never published
_cache_gen = [0]


def _invalidate_locked() -> None:
    _cache_gen[0] += 1
    _kc()._probe_cache.update({"at": 0.0, "result": None, "url": None, "agent": None})
    _kc()._caps_cache.update({"at": 0.0, "url": None, "caps": None})
    _kc()._caps_refresh.update({"url": None, "backoff": 0.0, "retry_at": 0.0})
    _kc()._server_mode.update({"url": None, "until": 0.0, "mode": None})


def reset_probe_cache() -> None:
    """Drop the cached boundary probe (tests; a forced re-probe). The cross-process
    catalog survives: it is keyed by the endpoint URL's keyed digest (saved_endpoint.py), so fakes
    and real never mix."""
    with _probe_lock:
        _invalidate_locked()
        # and a refusal of its KernelBox's tier, which the next answer decides afresh
        _kc()._mode_ask_failed.update({"url": None, "at": float("-inf")})
        _FORGOTTEN.clear()
        _kc()._storeless_noted.clear()
        _kc()._asking_behind.clear()
        if _kc()._PRIVATE_REFUSAL:
            if _mcp.offline_setting() == _kc()._PRIVATE_REFUSAL[0]:
                _mcp.set_offline(None)
            _kc()._PRIVATE_REFUSAL.clear()
    _mcp.forget_down()
    with _kc()._staged_lock:
        _kc()._staged.clear()


#: the stage of a probe whose capability values are of the wrong kind (kbox_shapes.caps_shape_error)
MALFORMED_CAPS_STAGE = "mcp-caps"
MALFORMED_CAPS_HINT = ("its server_status names a capability with a value of the wrong kind; "
                       "redeploy the KernelBox server, or report it if a redeploy does not fix it")


def _malformed_caps_error(bad: str) -> KboxMcpError:
    """Build the refusal for a malformed ``server_status`` capability payload."""
    return KboxMcpError(
        MALFORMED_CAPS_STAGE,
        f"the KernelBox server's status is malformed: {bad}",
        hint=MALFORMED_CAPS_HINT)


def _refuse_malformed_caps() -> None:
    """Raise the probe's own refusal when the selected boundary's last probe found its capabilities
    malformed, so a dispatch is refused by name rather than sent on a guess; a no-op otherwise."""
    try:
        url, _tok, agent = _mcp.resolve_boundary()
    except KboxMcpError:
        return
    with _probe_lock:
        r = _kc()._probe_cache["result"]
        mine = _kc()._probe_cache["url"] == url and _kc()._probe_cache["agent"] == agent
    if mine and isinstance(r, dict) and r.get("stage") == MALFORMED_CAPS_STAGE:
        raise KboxMcpError(MALFORMED_CAPS_STAGE, str(r.get("error") or "malformed capabilities"),
                           hint=r.get("hint"))


def _selected_url():
    """The endpoint this context's calls go to now, or None."""
    try:
        return _mcp.resolve_boundary()[0]
    except Exception:                       # noqa: BLE001 - none selected
        return None


# The GPU catalog is deployment configuration, so it is kept across processes, keyed by
# (endpoint URL's digest, agent): ``selectable`` is tier-dependent. No token or URL touches this file.
_CATALOG_CACHE_TTL_S = 24 * 3600.0
# a stamp may lead now by this much (NTP skew); past it the clock is wrong, and an
# unbounded lead would never expire
_CATALOG_SKEW_S = 300.0
_CATALOG_CACHE_ENV = "KBOX_MCP_CATALOG_CACHE"
_CACHE_DIR_ENV = "KBOX_MCP_CACHE_DIR"
_CATALOG_CACHE_NAME = "gpu-catalog.json"
_CATALOG_SCHEMA = "kernelscope/gpu-catalog-cache@3"
# @3 adds the server's capabilities, tool list and version, each under its own stamp, so a
# fresh op worker skips ~850 ms of MCP round trips; an @2 file still reads
_CATALOG_SCHEMAS = ("kernelscope/gpu-catalog-cache@2", "kernelscope/gpu-catalog-cache@3")
# capability/tool answers share the catalog's 24 h disk ceiling; in memory they still
# expire at _CAPS_TTL_S, and the disk value only seeds that
_CAPS_CACHE_ENV = "KBOX_MCP_CAPS_CACHE"


def cache_dir() -> str:
    """Where the cross-process catalog lives (XDG cache: the config dir holds credentials).
    An explicit ``KBOX_MCP_CACHE_DIR`` is the directory itself."""
    d = os.environ.get(_CACHE_DIR_ENV, "").strip()
    if d:
        return os.path.expanduser(d)
    base = os.environ.get("XDG_CACHE_HOME", "").strip() or "~/.cache"
    return os.path.join(os.path.expanduser(base), "kernelbox-mcp")


def _catalog_cache_path() -> str:
    return os.path.join(cache_dir(), _CATALOG_CACHE_NAME)


def _agent_label(prefer_admin: bool = False) -> Optional[str]:
    """Who the next call would authenticate as (``rsi_core.mcp.resolve_agent``'s label), or None; never
    raises. The catalog cache's tier component: ``KBOX_MCP_AGENT`` is empty on the normal
    path, so it would file every tier under one key. ``prefer_admin`` as in
    ``resolve_agent`` (``gpu_catalog`` is no admin tool). None disables the cache both
    ways: there is no shared "unknown" bucket a real agent's catalog could leak into."""
    try:
        return _mcp.resolve_agent(prefer_admin)[1]
    except Exception:                              # noqa: BLE001 — advisory
        return None


def _catalog_key(url: Optional[str] = None, agent: Optional[str] = None) -> Optional[str]:
    """Which stored catalog is ours: the endpoint plus the agent (a name, or an opaque
    digest; never a token). Writers pass the ``url`` and ``agent`` their calls went out
    on. None, so no read or write, when either half is unknown, and in a page worker, whose answers
    are its person's own KernelBox's and stay in its memory (keyed under rsi_core.mcp.RELAY_URL)."""
    if _mcp.relayed():
        return None
    if url is None and agent is None:
        # one resolution for both halves: a switch between two reads would mix them
        try:
            url, _tok, agent = _mcp.resolve_boundary()
        except Exception:                          # noqa: BLE001 — advisory
            return None
    u = url if url is not None else _mcp.endpoint_url()
    if not u:
        return None
    a = agent if agent is not None else _agent_label()
    if a is None:
        return None
    # the file keeps the endpoint's digest, never its URL; no digest (no endpoint key), no key
    # (saved_endpoint.py)
    eid = saved_endpoint.endpoint_id(u)
    return None if eid is None else eid + "|" + a


def _fresh(at) -> bool:
    """Within the TTL and at most ``_CATALOG_SKEW_S`` ahead of now."""
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return False
    age = _kc().time.time() - float(at)
    return -_CATALOG_SKEW_S <= age <= _CATALOG_CACHE_TTL_S


def _entry_fresh(entry: dict) -> bool:
    """Does any stamped part of a cache entry (catalog, caps, tools) still have life?"""
    if _fresh(entry.get("at")):
        return True
    for name in ("caps", "tools"):
        part = entry.get(name)
        if isinstance(part, dict) and _fresh(part.get("at")):
            return True
    return False


def _disk_entry_read(url: Optional[str] = None, agent: Optional[str] = None) -> Optional[dict]:
    """This endpoint+agent's whole cache entry, or None; never raises, never touches the
    network, off when offline. The entry must name its own key (fail closed), so a map
    rewritten by anything else is never read as another boundary's answer. Every read drops the
    entries keyed by an endpoint URL from the file first (:func:`_without_url_keys`), whether or
    not this process can digest an endpoint."""
    if not _flag(_CATALOG_CACHE_ENV, True):
        return None
    path = _catalog_cache_path()
    obj = _without_url_keys(path, _kc()._read_json(path))
    if _mcp.offline_reason() is not None:
        return None
    key = _catalog_key(url, agent)
    if key is None:
        return None
    entry = None
    if isinstance(obj, dict) and obj.get("schema") in _CATALOG_SCHEMAS:
        entries = obj.get("entries")
        entry = entries.get(key) if isinstance(entries, dict) else None
    if not isinstance(entry, dict):
        return None
    named = entry.get("key")
    if named is not None and named != key:
        return None
    return entry


def _without_url_keys(path: str, obj):
    """``obj``, the shared file as read, without the entries a release before endpoint digests keyed
    by the endpoint's URL (saved_endpoint.py); the file loses them too, under its lock, so no URL
    stays in it for a day. Advisory: a file it cannot rewrite now is rewritten at a later read."""
    entries = obj.get("entries") if isinstance(obj, dict) else None
    if not isinstance(entries, dict) or not any("://" in k for k in entries):
        return obj
    with contextlib.suppress(Exception), _disk_lock(path) as held:
        if held:
            now = _kc()._read_json(path) or {}
            kept = now.get("entries") if isinstance(now.get("entries"), dict) else {}
            _write_catalog(path, {k: v for k, v in kept.items() if "://" not in k})
    return dict(obj, entries={k: v for k, v in entries.items() if "://" not in k})


def _disk_part(entry: Optional[dict], name: str) -> Optional[dict]:
    """A fresh stamped part (``caps``/``tools``) of a cache entry, or None."""
    part = (entry or {}).get(name)
    if not isinstance(part, dict) or "value" not in part \
            or not _fresh(part.get("at")):
        return None
    return part


def _disk_age(at) -> float:
    try:
        return max(0.0, _kc().time.time() - float(at))
    except (TypeError, ValueError):
        return 0.0


def _catalog_cache_read() -> Optional[dict]:
    entry = _disk_entry_read()
    if entry is None or not _fresh(entry.get("at")):
        return None
    return _valid_catalog(entry.get("gpu_catalog"))


def _catalog_cache_write(catalog: dict, url: Optional[str] = None,
                         agent: Optional[str] = None) -> None:
    """Store this endpoint+agent's catalog for every process on the box (advisory)."""
    _kc()._disk_cache_write(url=url, agent=agent, catalog=catalog)


def _disk_cache_write(url: Optional[str] = None, agent: Optional[str] = None,
                      *, catalog: Optional[dict] = None,
                      caps: Optional[dict] = None,
                      tools: Optional[list] = None,
                      version: Optional[str] = None) -> bool:
    """Publish any of this endpoint+agent's deployment answers (advisory), and say whether the disk now
    holds no older answer for them than this one: False when the write was skipped or failed. The temp name
    carries pid + thread + entropy (handler threads write too); the publish is atomic.
    Sibling entries are not locked: a lost one costs a re-probe, never a wrong answer. The
    server version rides inside the entry: a new version drops the caps and tools."""
    if not _flag(_CATALOG_CACHE_ENV, True):
        return True                         # no disk cache, so nothing stale there either
    if caps is not None or tools is not None:
        if not _flag(_CAPS_CACHE_ENV, True):
            caps = tools = None
    key = _catalog_key(url, agent)
    if key is None:
        return True
    catalog = catalog if _valid_catalog(catalog) is not None else None
    if catalog is None and caps is None and tools is None and version is None:
        return True
    path = _catalog_cache_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except OSError:
        return False
    with _disk_lock(path) as held:
        if held:            # else skipped: an unwritten answer only costs another process a probe
            return _disk_cache_publish(path, key, catalog, caps, tools, version)
    return False


#: how long a read-modify-replace of the shared file waits for its lock, in short non-blocking
#: tries, before it decides without it (_disk_cache_write skips, _disk_forget_caps goes ahead)
_DISK_LOCK_WAIT_S = 1.0
_DISK_LOCK_STEP_S = 0.02
# Every lock descriptor this process has open now (_disk_lock), held or still being tried. A forked
# child closes its copies at once and marks them dropped (os.register_at_fork), so a child of a
# thread that held one never keeps the lock, and its own unwinding of that context touches no
# descriptor: the number may already be another file of the child's.
_OPEN_LOCKS: set = set()


class _LockFd:
    """One open lock descriptor, with the process that opened it."""

    __slots__ = ("fd", "pid", "dropped", "__weakref__")

    def __init__(self, fd: int):
        self.fd, self.pid, self.dropped = fd, os.getpid(), False

    def mine(self) -> bool:
        """Whether this process still owns the descriptor (it opened it, and no fork dropped it)."""
        return not self.dropped and self.pid == os.getpid()


def _drop_inherited_locks() -> None:
    for lk in list(_OPEN_LOCKS):
        lk.dropped = True
        with contextlib.suppress(OSError):
            os.close(lk.fd)
    _OPEN_LOCKS.clear()


def _open_lock(lock_path: str) -> Optional[int]:
    """A descriptor of ``lock_path``, or None when it is not this user's regular file. The open
    neither follows a symlink nor waits (a FIFO someone planted opens at once and is refused)."""
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                     0o600)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid():
            return fd
    except OSError:
        pass
    os.close(fd)
    return None


@contextlib.contextmanager
def _disk_lock(path: str):
    """Hold ``<path>.lock`` while a read-modify-replace of the shared file runs -> True, or False
    when it could not be had within _DISK_LOCK_WAIT_S. A writer that read the entry before a
    forget (_disk_forget_caps) then cannot publish the forgotten capabilities again. Each holder
    does one small read and one atomic replace. The lock is only ever tried without blocking, so a
    lock another process keeps, or a lock file someone else owns or replaced with a FIFO, costs at
    most _DISK_LOCK_WAIT_S, and a flock that fails outright (ENOLCK) is no lock. It is released
    explicitly, so a child forked meanwhile never holds it, and a forked child's unwinding of the
    context leaves the descriptor number alone (_LockFd.mine)."""
    fd = _open_lock(path + ".lock")
    if fd is None:
        yield False
        return
    lk = _LockFd(fd)
    _OPEN_LOCKS.add(lk)
    locked = False
    try:
        deadline = _kc().time.monotonic() + _kc()._DISK_LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                if _kc().time.monotonic() >= deadline:
                    break
                _kc().time.sleep(_DISK_LOCK_STEP_S)
            except OSError:
                break
        yield locked
    finally:
        _OPEN_LOCKS.discard(lk)
        if lk.mine():
            if locked:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)


def _disk_cache_publish(path, key, catalog, caps, tools, version) -> bool:
    """_disk_cache_write's read-modify-replace, under _disk_lock: whether it landed."""
    try:
        obj = _kc()._read_json(path) or {}
        entries = obj.get("entries")
        entries = entries if isinstance(entries, dict) else {}
        prev = entries.get(key)
        entry = dict(prev) if isinstance(prev, dict) else {}
        if version is not None and entry.get("server_version") not in (None, version):
            entry.pop("caps", None)
            entry.pop("tools", None)
        now = _kc().time.time()
        # one stamp per stored thing: a caps-only write must not keep the catalog fresh
        if catalog is not None:
            entry["gpu_catalog"] = catalog
            entry["at"] = now
        if caps is not None:
            entry["caps"] = {"at": now, "value": dict(caps)}
        if tools is not None:
            entry["tools"] = {"at": now, "value": sorted(tools)}
        if version is not None:
            entry["server_version"] = version
        entry["key"] = key
        entries[key] = entry
        entries = {k: v for k, v in entries.items() if isinstance(v, dict) and _entry_fresh(v)}
        _write_catalog(path, entries)
    except Exception:                          # noqa: BLE001 — advisory
        return False
    return True


def _write_catalog(path, entries) -> None:
    """Replace the shared catalog file whole: 0600, because the key carries the endpoint's digest and
    maybe a token verifier; an advisory cache, so no fsync."""
    _rio.atomic_write_json(path, {"schema": _CATALOG_SCHEMA, "entries": entries}, fsync=False,
                           create_mode=0o600)


def cached_probe():
    """The last probe result if still fresh, else the cross-process catalog, else None;
    never probes. For request paths whose contract is one dispatch. Spawned op workers
    start with empty globals, hence the disk fallback (an sm_120 cubin once went out with
    no ``gpu_type``); a disk answer carries no ``server_status``. Offline is checked first,
    so switching off takes effect at once."""
    if _mcp.offline_reason() is not None:
        return None
    try:
        cur_url, _tok, cur_agent = _mcp.resolve_boundary()
    except KboxMcpError:
        cur_url, cur_agent = None, None
    with _probe_lock:
        if (_kc()._probe_cache["result"] is not None
                and _kc()._probe_cache["url"] == cur_url
                and _kc()._probe_cache["agent"] == cur_agent
                and _kc().time.monotonic() - _kc()._probe_cache["at"] < _kc()._PROBE_CACHE_TTL_S):
            return _kc()._probe_cache["result"]
    cat = _kc()._catalog_cache_read()
    if cat is not None:
        return {"ok": True, "gpu_catalog": cat, "cached_catalog": True}
    return None


def probe(*, force: bool = False) -> dict:
    """Live server_status + gpu_catalog, cached ``_PROBE_CACHE_TTL_S``: ``{"ok": True,
    "server_status", "gpu_catalog"}`` or the KboxMcpError payload (/api/status embeds it)."""
    return _kc()._probe_bound(force=force)[0]


def _probe_bound(*, force: bool = False, expect_url: Optional[str] = None,
                 retry_failed: bool = False) -> Tuple[dict, Optional[str]]:
    """``probe()`` plus the endpoint the answer is cached under, or None when the boundary
    moved or a forget landed while it was on the wire. ``expect_url``: send nothing once
    the boundary left it. ``retry_failed``: reuse a cached probe only when it succeeded."""
    try:
        url, token, agent = _mcp.resolve_boundary()
        err = None
    except KboxMcpError as e:
        url, agent, err = None, None, e
    if force:
        _mcp.forget_down(url)
    if expect_url is not None and url != expect_url:
        return KboxMcpError("mcp-config", f"boundary moved from {expect_url} "
                            f"to {url}").to_payload(), None
    with _probe_lock:
        gen = _cache_gen[0]
        cached = _kc()._probe_cache["result"]
        # keyed by endpoint and agent: `selectable` is the tier's answer
        if (cached is not None and not force and _kc()._probe_cache["url"] == url
                and _kc()._probe_cache["agent"] == agent
                and _kc().time.monotonic() - _kc()._probe_cache["at"] < _kc()._PROBE_CACHE_TTL_S
                and (cached.get("ok") or not retry_failed)):
            return cached, url
    caps, published = None, False
    if err is not None:
        result = err.to_payload()
    else:
        # a live probe blocks its caller: its own span says which step of an op paid it
        from . import stages
        asked = _kc().time.monotonic()
        with stages.span("kbox_probe"):
            result = _mcp.probe(config=(url, token), timeout_s=45.0)
        bad = status_caps_error(result.get("server_status")) if result.get("ok") else None
        if bad is not None:
            # a malformed answer is no answer: kept only as this refusal, which the dispatch raises
            # by name (_refuse_malformed_caps), and never as capabilities
            result = _malformed_caps_error(bad).to_payload()
        if result.get("ok"):
            status, catalog = result["server_status"], result["gpu_catalog"]
            caps = _caps_of(status)
            ver = _server_version(status)
            if ver is not None and ver != _kc()._disk_version(url, agent):
                # another build of the server: retire the cached tool list too
                with _probe_lock:
                    _tools_cache.update({"at": 0.0, "url": None, "names": None})
            published = _kc()._disk_cache_write(url=url, agent=agent, catalog=catalog, caps=caps, version=ver)
    try:
        now_url, _tok, now_agent = _mcp.resolve_boundary()
        moved = (now_url, now_agent) != (url, agent)
    except KboxMcpError:
        moved = url is not None
    with _probe_lock:
        if gen != _cache_gen[0] or moved:
            return result, None
        now = _kc().time.monotonic()
        _kc()._probe_cache.update({"at": now, "result": result, "url": url, "agent": agent})
        # the in-memory caps follow the probe that wrote the disk copy
        if caps is not None:
            _kc()._caps_cache.update({"at": now, "url": url, "caps": dict(caps)})
            if published:
                # a live answer that replaced the disk record, which may seed again; one that could not
                # (a read-only cache) leaves the stale record there, so the mark stays
                _FORGOTTEN.discard(url)
            _kc()._note_mode_locked(url, result["server_status"], asked)
        if _kc()._PRIVATE_REFUSAL and _serve_mode.remote_keep_nothing():
            # what that KernelBox said under another tier (its queue too) never reaches the person
            result = _kc()._EphemeralRefusal(*_kc()._PRIVATE_REFUSAL[0]).to_payload()
            _kc()._probe_cache.update({"at": now, "result": result, "url": url, "agent": agent})
            _kc()._caps_cache.update({"at": 0.0, "url": None, "caps": None})
    return result, url


def _last_server_version() -> Optional[str]:
    """What the selected boundary's KernelBox server called itself at its last good probe, from
    memory only (the About box: never a fetch on the status path); "" when it answered but named no
    build (an older server), None before a probe. A probe of another boundary (a switch preview, a
    run's own boundary) shares the one slot, so it is left out."""
    try:
        cur_url, _tok, cur_agent = _mcp.resolve_boundary()
    except KboxMcpError:
        return None
    with _probe_lock:
        cached, url, agent = _kc()._probe_cache["result"], _kc()._probe_cache["url"], _kc()._probe_cache["agent"]
    if (url, agent) != (cur_url, cur_agent) or not isinstance(cached, dict) or not cached.get("ok"):
        return None
    return _server_version(cached.get("server_status")) or ""


def _caps_peek() -> dict:
    """The current endpoint's cached capabilities (memory, then disk), ``{}`` without;
    never a network call."""
    try:
        url, token, agent = _mcp.resolve_boundary()
    except KboxMcpError:
        return {}
    caps = None
    with _probe_lock:
        c = _kc()._caps_cache
        if c["caps"] is not None and c["url"] == url:
            caps = dict(c["caps"])
    if caps is None:
        seed = _kc()._disk_seed("caps", url)
        caps = dict(seed[0]) if seed is not None and isinstance(seed[0], dict) else {}
    return caps


def held_caps(url: str) -> Optional[dict]:
    """The capabilities this process holds as ``url``'s answer (fetched, or seeded from its disk
    entry; an old worker's ``{}`` included), or None. What tells that answer apart from the ``{}``
    :func:`capabilities` gives for a probe that failed, or that a forget or a move discarded."""
    with _probe_lock:
        c = _kc()._caps_cache
        return dict(c["caps"]) if c["caps"] is not None and c["url"] == url else None


def _disk_version(url: Optional[str] = None, agent: Optional[str] = None) -> Optional[str]:
    """The server version the stored entry was taken under, or None."""
    entry = _disk_entry_read(url, agent) or {}
    v = entry.get("server_version")
    return v if isinstance(v, str) and v else None


# The endpoints whose capabilities this process forgot (forget_caps) and has had no live answer
# from since (_probe_bound clears it): their disk records seed nothing here
_FORGOTTEN: set = forksafe.fresh(set())


def _disk_seed(name: str, url: str) -> Optional[Tuple[Any, float]]:
    """``(value, age_s)`` of a stamped part of this endpoint's entry, or None; the age lets a
    seeded value expire on the clock a fetched one would. Capabilities and tools seed nothing for
    an endpoint this process forgot until it answers live again (_FORGOTTEN), and capabilities seed
    only from a record that does not say storeless (:func:`_seedable_caps`)."""
    if name in ("caps", "tools"):
        with _probe_lock:
            if url in _FORGOTTEN:
                return None
    part = _disk_part(_disk_entry_read(url=url), name)
    if part is None:
        return None
    if name == "caps" and not _seedable_caps(part["value"]):
        return None
    return part["value"], _disk_age(part.get("at"))


def _seedable_caps(caps) -> bool:
    """Whether capabilities read from disk may stand for the server until they are refreshed: any
    record but one whose server said it is storeless. A KernelBox may restart in the other mode on
    the same endpoint, and a record from another process cannot tell. Trusting a record that says
    the server stages (``storeless: false``), or one without the key from a KernelBox older than the
    storeless mode, which cannot be storeless, costs at most one refused call when the server has
    become storeless: call_throttled forgets the answer, and the next call asks afresh. A record
    that says storeless would go wrong silently when the server stages again, because nothing
    sent inline is refused, so it is not trusted and the process asks."""
    return isinstance(caps, dict) and caps.get(STORELESS_KEY) is not True


# A deployment's features change only on redeploy: an expired value is served as-is and
# refreshed by one background worker. A dispatch refused for a missing ref calls
# forget_caps() (mcp_exec._dispatch_with_restage, mcp_trace's retry).
_CAPS_TTL_S = 600.0
# A storeless answer is refreshed sooner, in the background, because a server that stages again
# would refuse nothing this serve sends inline, so nothing else would correct it.
_STORELESS_CAPS_TTL_S = 30.0
# a failed refresh keeps the stale value; retries double up to the cap
_CAPS_REFRESH_BACKOFF_S = 5.0
_CAPS_REFRESH_BACKOFF_MAX_S = 300.0
_caps_cache: dict = forksafe.fresh(kbox_caps.ResettableDict({"at": 0.0, "url": None, "caps": None}))
# under _probe_lock: ``flight`` is the one refresh thread in flight, released only by it;
# backoff/retry_at belong to ``url``
_caps_refresh: dict = forksafe.fresh(kbox_caps.ResettableDict({"flight": None, "url": None, "backoff": 0.0, "retry_at": 0.0}))

def _caps_age_s() -> Optional[float]:
    """Seconds since the cached capabilities were fetched, or None."""
    with _probe_lock:
        if _kc()._caps_cache["caps"] is None:
            return None
        return _kc().time.monotonic() - _kc()._caps_cache["at"]


def _fresh_caps() -> Optional[dict]:
    """A fresh capability probe that never wipes the shared cache (a forget would let
    concurrent callers read {}): it replaces the cached answer only on success; None when
    the boundary does not answer. For a caller about to refuse on a cached answer."""
    try:
        url, token, agent = _mcp.resolve_boundary()
    except KboxMcpError:
        return None
    with _probe_lock:
        gen = _cache_gen[0]
        before = (dict(_kc()._caps_cache) if _kc()._caps_cache["url"] == url
                  and _kc()._caps_cache["caps"] else None)
    p, bound = _kc()._probe_bound(force=True, expect_url=url)
    if not p.get("ok") or bound != url:
        return None
    caps = _caps_of(p.get("server_status"))
    # an answer with no capability set would make later checks trust every recipe: the
    # last real answer goes back, here and on disk
    if not {k: v for k, v in caps.items() if not k.startswith(("config.", "status."))}:
        if before is not None:
            with _probe_lock:
                if gen == _cache_gen[0] and _kc()._caps_cache["url"] == url:
                    _kc()._caps_cache.update(before)
            try:
                _kc()._disk_cache_write(url=url, agent=agent, caps=dict(before["caps"]))
            except Exception:                 # noqa: BLE001 — advisory
                pass
        return None
    with _probe_lock:
        if gen != _cache_gen[0]:
            return None
        _kc()._caps_cache.update({"at": _kc().time.monotonic(), "url": url, "caps": caps})
    return dict(caps)


def forget_caps() -> int:
    """Drop the cached capabilities and the probe under them, and the disk copy: a dispatch
    proved them wrong. The catalog stays: it is deployment configuration. Until this process has a
    live answer from the endpoint again, it seeds nothing from disk for it (_FORGOTTEN), because
    the disk copy may outlive the forget (a read-only cache directory, or a writer that raced it).
    Returns the cache generation the forget made."""
    try:
        url = _mcp.resolve_boundary()[0]
    except Exception:                       # noqa: BLE001 - no boundary: nothing to mark
        url = None
    with _probe_lock:
        _invalidate_locked()
        gen = _cache_gen[0]
        _tools_cache.update({"at": 0.0, "url": None, "names": None})
        if url is not None:
            _FORGOTTEN.add(url)
    _kc()._disk_forget_caps()
    return gen


def _disk_forget_caps() -> None:
    """Remove the capability and tool parts of this endpoint+agent's stored entry
    (advisory)."""
    if not _flag(_CATALOG_CACHE_ENV, True):
        return
    key = _catalog_key()
    if key is None:
        return
    path = _catalog_cache_path()
    with _disk_lock(path):
        # with the lock or without it: removing is the safe direction, and a writer that races an
        # unlocked forget publishes at worst a record the seeding rule and the 30 s refresh bound
        _disk_forget_publish(path, key)


def _disk_forget_publish(path, key) -> None:
    """_disk_forget_caps's read-modify-replace, under _disk_lock."""
    try:
        obj = _kc()._read_json(path)
        entries = obj.get("entries") if isinstance(obj, dict) else None
        entry = entries.get(key) if isinstance(entries, dict) else None
        if not isinstance(entry, dict) or not ("caps" in entry or "tools" in entry):
            return
        entry = dict(entry)
        entry.pop("caps", None)
        entry.pop("tools", None)
        entries = dict(entries)
        entries[key] = entry
        _write_catalog(path, entries)
    except Exception:                          # noqa: BLE001 — advisory
        pass


# The server's tool list, cached per endpoint: a client learns what a deployment can do
# from it, never from a version. A listing failure is unknown, not absent.
_TOOLS_TTL_S = 600.0
_tools_cache: dict = forksafe.fresh(kbox_caps.ResettableDict({"at": 0.0, "url": None, "names": None}))
# why this thread's last listing failed: a timeout means a slow or cold server, which the
# async run form handles. Per thread, so prewarm and prefetch threads decide no run's path.
_tools_tls = forksafe.fresh(threading.local())


def _set_listing_error(e: Optional[BaseException]) -> None:
    _tools_tls.error = e


def _listing_error() -> Optional[BaseException]:
    return getattr(_tools_tls, "error", None)


def tool_names(*, timeout_s: Optional[float] = None) -> Optional[set]:
    """The tool names the server lists, cached per endpoint; None when unconfigured or the
    listing failed (unknown: callers take the path that works on every server)."""
    try:
        url, token, agent = _mcp.resolve_boundary()
    except KboxMcpError:
        return None
    if url == _mcp.RELAY_URL:
        return set(_kc().RELAYED_TOOLS)              # a page worker lists no tools; these are its own
    with _probe_lock:
        c = _tools_cache
        if (c["names"] is not None and c["url"] == url
                and _kc().time.monotonic() - c["at"] < _kc()._TOOLS_TTL_S):
            return set(c["names"])
        cold = c["names"] is None or c["url"] != url
        gen = _cache_gen[0]
    if cold:
        # a fresh worker: seed from the box's copy at its real age
        seed = _kc()._disk_seed("tools", url)
        if seed is not None and isinstance(seed[0], list):
            with _probe_lock:
                if gen == _cache_gen[0] and (_tools_cache["names"] is None
                                             or _tools_cache["url"] != url):
                    _tools_cache.update({"at": _kc().time.monotonic() - seed[1],
                                         "url": url, "names": set(seed[0])})
                c = _tools_cache
                if (c["names"] is not None and c["url"] == url
                        and _kc().time.monotonic() - c["at"] < _kc()._TOOLS_TTL_S):
                    return set(c["names"])
    t = timeout_s if timeout_s is not None else min(30.0, _mcp.call_timeout_s())
    _set_listing_error(None)
    try:
        names = _mcp.dispatch_list_tools(url, token, budget_clock.left(t))
    except budget_clock.BudgetExpired:
        raise
    except Exception as e:                        # noqa: BLE001
        _kc()._log.info("kbox tool listing for %s failed (%s: %s); treating the "
                  "tool set as unknown", url, type(e).__name__, e)
        _set_listing_error(e)
        return None
    with _probe_lock:
        if gen == _cache_gen[0]:
            _tools_cache.update({"at": _kc().time.monotonic(), "url": url, "names": set(names)})
    _kc()._disk_cache_write(url=url, agent=agent, tools=list(names))
    return set(names)


#: the second, longer listing wait after one that timed out (a cold router)
_TOOLS_RETRY_S = 60.0


def _listing_timed_out() -> bool:
    """Did the last tool listing fail on a deadline, not an unreachable server?"""
    return _is_timeout(_listing_error())


def has_tool(name: str) -> Optional[bool]:
    """True / False when the server's tool list is known, None when not."""
    names = _kc().tool_names()
    return None if names is None else (name in names)


def prewarm_boundary(timeout_s: float = 30.0) -> str:
    """Do a spawned worker's boundary work before its first op: the answers (caps, tools)
    and the session (~400 ms through a tunnel). Best effort; one line says what happened.
    Never on a request path."""
    off = _mcp.offline_reason()
    if off is not None:
        return "offline"
    try:
        url, token, _agent = _mcp.resolve_boundary()
    except KboxMcpError as e:
        return f"unconfigured ({e.stage})"
    what = []
    try:
        what.append("caps" if _kc().capabilities() else "caps:empty")
    except Exception as e:                         # noqa: BLE001
        what.append(f"caps:{type(e).__name__}")
    try:
        what.append("tools" if _kc().tool_names() else "tools:unknown")
    except Exception as e:                         # noqa: BLE001
        what.append(f"tools:{type(e).__name__}")
    if _mcp.session_reuse_enabled():
        try:
            holder = _mcp.get_session(url, token, timeout_s)
            what.append("session")
        except BaseException as e:                 # noqa: BLE001
            what.append(f"session:{type(e).__name__}")
        else:
            try:                                   # warms the httpx pool
                holder.ping_sync(min(10.0, timeout_s))
                what.append("ping")
            except BaseException as e:             # noqa: BLE001
                what.append(f"ping:{type(e).__name__}")
    return " ".join(what)


_prewarm_started: set = forksafe.fresh(set())     # boundaries a prewarm_boundary_behind thread went to


def prewarm_boundary_behind() -> None:
    """Fire-and-forget :func:`prewarm_boundary` and a probe, once per boundary and process: a
    one-shot CLI capture's dispatch paid them after its build (1.8-2.6 s through a warm Modal
    server, 13 s when the server's container was down) and now finds them done."""
    if _mcp.offline_reason() is not None:
        return
    pinned = _pinned_boundary()      # the caller's selection, as stage_blob_behind
    with _probe_lock:
        if pinned in _kc()._prewarm_started:
            return
        _kc()._prewarm_started.add(pinned)

    def _warm():
        try:
            with _mcp.using(pinned):
                _kc().prewarm_boundary()
                _kc().probe()
                for k in range(_kc().PAGE_LANES):      # fetch_blobs' sessions, opened before they page
                    _mcp.open_session(f"page{k}")
        except BaseException:                    # noqa: BLE001 - only an optimization
            pass
    _start_daemon("kbox-boundary-prewarm", _warm)


def _caps_ttl_s(caps: dict) -> float:
    """How long a cached capabilities answer serves before a background refresh: a storeless
    answer, or a server still reading its GPUs' locality facts (or whose read failed and is tried
    again after 60 s), is asked again sooner."""
    if (caps.get(STORELESS_KEY) is True
            or (caps.get(LOCALITY_KEY) or {}).get("state") in ("reading", "unknown")):
        return _kc()._STORELESS_CAPS_TTL_S
    return _kc()._CAPS_TTL_S


def _caps_refresh_due() -> bool:
    """Whether capabilities() should be asked: the current endpoint's answer in memory is past its
    TTL, or memory holds none for it, so what _caps_peek() serves came from the disk entry (a
    restarted serve), which only capabilities() seeds into memory at its real age and refreshes."""
    try:
        url, _token, _agent = _mcp.resolve_boundary()
    except KboxMcpError:
        return False
    with _probe_lock:
        caps = _kc()._caps_cache["caps"]
        if caps is None or _kc()._caps_cache["url"] != url:
            return True
        return _kc().time.monotonic() - _kc()._caps_cache["at"] >= _caps_ttl_s(caps)


def capabilities() -> dict:
    """The server's ``capabilities``, or ``{}`` when down or too old. Callers branch on it
    to save a doomed round trip; the per-result echo stays the load-bearing check. Cached
    per endpoint: a stale value returns at once and refreshes in the background, and a
    fresh process seeds from the disk entry, so only a missing entry or a forget blocks."""
    try:
        url, token, agent = _mcp.resolve_boundary()
    except KboxMcpError:
        return {}
    with _probe_lock:
        cold = _kc()._caps_cache["caps"] is None or _kc()._caps_cache["url"] != url
        gen0 = _cache_gen[0]
    if cold:
        # seed outside the lock at its real age, so expiry and refresh stay in charge
        seed = _kc()._disk_seed("caps", url)
        if seed is not None and isinstance(seed[0], dict):
            with _probe_lock:
                if gen0 == _cache_gen[0] and (
                        _kc()._caps_cache["caps"] is None
                        or _kc()._caps_cache["url"] != url):
                    _kc()._caps_cache.update({"at": _kc().time.monotonic() - seed[1],
                                        "url": url, "caps": dict(seed[0])})
    hit = worker = None
    with _probe_lock:
        gen = _cache_gen[0]
        c, r = _kc()._caps_cache, _kc()._caps_refresh
        now = _kc().time.monotonic()
        if c["caps"] is not None and c["url"] == url:
            hit = dict(c["caps"])
            if (now - c["at"] >= _caps_ttl_s(hit) and r["flight"] is None
                    and not (r["url"] == url and now < r["retry_at"])):
                worker = r["flight"] = threading.Thread(
                    target=_kc()._refresh_caps_bg,
                    args=(url, gen, _pinned_boundary()),   # as stage_blob_behind
                    daemon=True, name="kbox-caps-refresh")
    if worker is not None:
        try:
            worker.start()
        except RuntimeError as e:             # thread limit: serve stale
            # a log a self-host install keeps (KG_HOME/logs/serve.log): the endpoint as records name it
            _kc()._log.warning("kbox capability refresh for %s could not start: %s",
                               saved_endpoint.redact_text(url), e)
            _kc()._refresh_done(worker, url, gen, False)
    if hit is not None:
        return hit
    caps = _kc()._fetch_caps(url, gen)
    return dict(caps) if caps is not None else {}


def _fetch_caps(url: str, gen: int, *, refresh: bool = False) -> Optional[dict]:
    """Probe and publish ``url``'s capabilities under ``gen``, or None when the answer is
    not theirs. A background ``refresh`` retries a cached failure."""
    p, bound = _kc()._probe_bound(expect_url=url, retry_failed=refresh)
    if not p.get("ok") or bound != url:
        return None
    caps = _caps_of(p.get("server_status"))
    with _probe_lock:
        if gen != _cache_gen[0]:
            return None
        _kc()._caps_cache.update({"at": _kc().time.monotonic(), "url": url, "caps": caps})
    return caps


def _refresh_caps_bg(url: str, gen: int, pinned: Optional[str] = None) -> None:
    ok = False
    try:
        with _mcp.using(pinned):                       # the caller's selection, which a thread lacks
            ok = _kc()._fetch_caps(url, gen, refresh=True) is not None
    except Exception as e:                        # noqa: BLE001 — a worker
        _kc()._log.warning("kbox capability refresh for %s raised %s: %s", saved_endpoint.redact_text(url),
                           type(e).__name__, saved_endpoint.redact_text(str(e)))
    finally:
        _kc()._refresh_done(threading.current_thread(), url, gen, ok)


def _refresh_done(worker, url: str, gen: int, ok: bool) -> None:
    """Release ``worker``'s slot and record ``url``'s outcome, unless a forget superseded it."""
    with _probe_lock:
        r = _kc()._caps_refresh
        if r["flight"] is worker:
            r["flight"] = None
        if gen != _cache_gen[0]:
            return
        if ok:
            r.update({"url": url, "backoff": 0.0, "retry_at": 0.0})
            return
        prev = r["backoff"] if r["url"] == url else 0.0
        wait = min(max(2 * prev, _CAPS_REFRESH_BACKOFF_S), _CAPS_REFRESH_BACKOFF_MAX_S)
        r.update({"url": url, "backoff": wait, "retry_at": _kc().time.monotonic() + wait})
    _kc()._log.warning("kbox capability refresh for %s did not land; serving the "
                 "stale value, next attempt in %.0fs", url, wait)


# a server whose lease is off (every Modal deploy) says so once per endpoint per window,
# instead of a call on every GPU op
_LEASE_OFF_MEMO_S = 600.0
_lease_off: dict = forksafe.fresh({})
_lease_off_lock = forksafe.fresh(threading.Lock())
