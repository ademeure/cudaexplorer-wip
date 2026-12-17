"""The file-read cache: bytes by content, derived results by content key."""
from __future__ import annotations

import os
from pathlib import Path
from kerneltools.sassedit import session as _session

_S = _session.current


# one apply reads the same bundle files many times (~300 ms per warm patch). The stat signature
# versions a file; derived results key on the content sha, so a copy under another path hits too

# stores and lock live on the Session (file_stat_keys, file_bytes, derived, file_lock)
_FILE_BYTES_BUDGET = 48 * 1024 * 1024
_DERIVED_CACHE_MAX = 512


def _file_sig(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns)


def _cached_file(path: Path) -> tuple[tuple[str, int, str], bytes]:
    """``((realpath, len, sha256), bytes)``; a stat hit skips the read. Only bytes whose stat held across
    the read are cached, so a writer never plants torn bytes; procfs and FIFOs bypass the cache."""
    rp = os.path.realpath(path)
    st = os.stat(rp)
    if not os.path.isfile(rp) or st.st_nlink == 0:
        data = Path(rp).read_bytes()
        return (rp, len(data), _tools._sha256_bytes(data)), data
    sig = _file_sig(st)
    s = _S()
    with s.file_lock:
        hit = s.file_stat_keys.get(rp)
        if hit is not None and hit[0] == sig:
            ck = hit[1]
            data = s.file_bytes.get(ck[2])
            if data is not None:
                s.file_bytes.move_to_end(ck[2])
                return ck, data
    data = Path(rp).read_bytes()
    ck = (rp, len(data), _tools._sha256_bytes(data))
    try:
        stable = _file_sig(os.stat(rp)) == sig
    except OSError:
        stable = False
    if not stable:
        return ck, data  # racy read: correct, never cached
    with s.file_lock:
        s.file_stat_keys[rp] = (sig, ck)
        s.file_bytes[ck[2]] = data
        s.file_bytes.move_to_end(ck[2])
        total = sum(len(v) for v in s.file_bytes.values())
        while total > _FILE_BYTES_BUDGET and len(s.file_bytes) > 1:
            _sha, dropped = s.file_bytes.popitem(last=False)
            total -= len(dropped)
        if len(s.file_stat_keys) > 4096:
            s.file_stat_keys.clear()
            s.file_stat_keys[rp] = (sig, ck)
    return ck, data


def _derived_get(key: tuple):
    s = _S()
    with s.file_lock:
        val = s.derived.get(key)
        if val is not None:
            s.derived.move_to_end(key)
        return val


def _derived_put(key: tuple, value: object) -> None:
    s = _S()
    with s.file_lock:
        s.derived[key] = value
        s.derived.move_to_end(key)
        while len(s.derived) > _DERIVED_CACHE_MAX:
            s.derived.popitem(last=False)


def _file_cache_clear() -> None:
    """Tests only: forget every cached read and derived result."""
    _S().clear_files()


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import tools as _tools  # noqa: E402
