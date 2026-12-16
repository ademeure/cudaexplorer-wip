"""File watching for iterate mode (stdlib, inotify on Linux, mtime polling elsewhere)."""
from __future__ import annotations

import os
import sys
import time


def _safe_mtime(path):
    """A (mtime_ns, size) fingerprint, 0 when absent: second-granularity mtimes merged two saves
    in one second, and size catches a same-mtime rewrite."""
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def _check_changes(watch_files, mtimes):
    changed = []
    for f in watch_files:
        mt = _safe_mtime(f)
        if mt != mtimes.get(f, (0, 0)):
            mtimes[f] = mt
            changed.append(f)
    return changed


_ITER_DATA_EXTS = (".h5", ".hdf5", ".pt", ".pth")


def _iter_data_files(directory):
    """Absolute paths of the data files (.h5, .hdf5, .pt, .pth) in a directory."""
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    return [
        os.path.abspath(os.path.join(directory, name))
        for name in sorted(names)
        if os.path.splitext(name)[1].lower() in _ITER_DATA_EXTS
    ]


def _iter_suite_signature(directory):
    """A stable signature of a suite directory's file names and mtimes."""
    return tuple(
        (os.path.basename(path), _safe_mtime(path))
        for path in _iter_data_files(directory)
    )


class _Watcher:
    """Watches paths: inotify on Linux, else mtime polling."""

    def __init__(self, paths, interval=0.3, force_poll=False):
        self.paths = [os.path.abspath(p) for p in paths]
        self.interval = interval
        self._inotify_fd = -1
        self._wd_to_dir = {}
        self._dir_to_names = {}
        self._watched_dirs = {
            p for p in self.paths
            if os.path.isdir(p)
        }
        self.mode = "poll"

        if sys.platform == "linux" and not force_poll:
            try:
                self._setup_inotify()
                self.mode = "inotify"
            except OSError:
                pass

        if self.mode == "poll":
            self._mtimes = {p: _safe_mtime(p) for p in self.paths}

    def _setup_inotify(self):
        import ctypes, ctypes.util, fcntl
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)

        fd = libc.inotify_init()
        if fd < 0:
            raise OSError("inotify_init failed")
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        self._inotify_fd = fd

        IN_MODIFY = 0x2
        IN_CLOSE_WRITE = 0x8
        IN_ATTRIB = 0x4
        IN_MOVED_TO = 0x80
        IN_CREATE = 0x100
        mask = IN_MODIFY | IN_CLOSE_WRITE | IN_ATTRIB | IN_MOVED_TO | IN_CREATE

        for p in self.paths:
            if os.path.isdir(p):
                self._dir_to_names.setdefault(p, set())
            else:
                d = os.path.dirname(p)
                self._dir_to_names.setdefault(d, set()).add(os.path.basename(p))

        for d in self._dir_to_names:
            wd = libc.inotify_add_watch(fd, d.encode(), mask)
            if wd < 0:
                self.close()
                raise OSError(f"inotify_add_watch failed for {d}")
            self._wd_to_dir[wd] = d

    def wait(self):
        """Block until a watched file changes; returns the changed paths."""
        if self.mode == "inotify":
            return self._wait_inotify()
        return self._wait_poll()

    def _wait_poll(self):
        while True:
            time.sleep(self.interval)
            changed = _check_changes(self.paths, self._mtimes)
            if changed:
                return changed

    def _parse_inotify_buffer(self, buf, changed):
        """Add the paths a raw inotify read names to ``changed``."""
        import struct
        offset = 0
        while offset < len(buf):
            wd, mask, cookie, name_len = struct.unpack_from("iIII", buf, offset)
            offset += 16
            name = buf[offset:offset + name_len].rstrip(b"\x00").decode(
                errors="replace")
            offset += name_len
            d = self._wd_to_dir.get(wd)
            if d is None:
                continue
            if d in self._watched_dirs:
                changed.add(d)
            if name in self._dir_to_names.get(d, set()):
                changed.add(os.path.join(d, name))

    def _wait_inotify(self):
        from rsi_core import fdwait
        while True:
            if not fdwait.readable(self._inotify_fd, 1.0):
                continue
            buf = os.read(self._inotify_fd, 8192)
            changed = set()
            self._parse_inotify_buffer(buf, changed)
            if changed:
                # Debounce: editors write several events per save; parse the drained buffer so
                # other files saved in the window are not lost.
                time.sleep(0.02)
                try:
                    drain = os.read(self._inotify_fd, 8192)
                except BlockingIOError:
                    drain = b""
                if drain:
                    self._parse_inotify_buffer(drain, changed)
                return list(changed)

    def close(self):
        if self._inotify_fd >= 0:
            os.close(self._inotify_fd)
            self._inotify_fd = -1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        # Close the fd even without close() or ``with``; ignore errors at shutdown.
        try:
            self.close()
        except Exception:
            pass
