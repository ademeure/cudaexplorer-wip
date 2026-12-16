#!/usr/bin/env python3
# Copyright (c) 2026 Aroun Demeure
# SPDX-License-Identifier: MIT
"""The loader of `libsass_engine` (sass-isa/native/sass_engine), `sass serve` inside this process.

`SASS_ENGINE_NATIVE` picks the engine sass_client runs:

- unset, empty, or 0/off/false/no: the `sass serve` subprocess, as before the library existed;
- 1/on/true/yes: the library, in this process, in place of the tree's own `sass` build. Beside an
  engine binary named by SASS_SERVE_BIN or its aliases, such as a release's pinned one, sass_client
  accepts it only as the pin's pair: the binary's sha256 is the pin's sass and the library's is the
  pin's library (ops/release/engine_pin.json, through tools/pinned_engine.py). The library is then
  the file libsass_engine.so beside that binary, as the generation's kg-ruler folder keeps the pair;
- shadow-strict: both, and a reply on which they differ raises NativeRefusal.

Any other word raises ValueError. When the library is asked for and cannot be used, the request
raises NativeRefusal with the reason; nothing falls back to the subprocess. `SASS_ENGINE_NATIVE_LIB`
names the library file instead of the crate's target/release, or instead of the file beside a named
engine binary, under the same pin. A process loads one library file once, and refuses once that file
holds other bytes, because the dynamic loader would keep the old code under the new name.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import stat
import sys
import threading
from pathlib import Path

from rsi_core import forksafe

ABI_VERSION = 2

_TRUE = frozenset({"1", "on", "true", "yes"})
_FALSE = frozenset({"", "0", "off", "false", "no"})
_LIB_NAME = "libsass_engine.dylib" if sys.platform == "darwin" else "libsass_engine.so"
_DEFAULT_LIB = str(Path(__file__).resolve().parent.parent / "native" / "sass_engine" / "target" / "release"
                   / _LIB_NAME)


class NativeRefusal(RuntimeError):
    """The library was asked for and cannot be used, or it answered otherwise than `sass serve`."""


def mode() -> str | None:
    """None for the `sass serve` subprocess, else "native" or "shadow-strict"."""
    word = os.environ.get("SASS_ENGINE_NATIVE", "").strip().lower()
    if word in _FALSE:
        return None
    if word in _TRUE:
        return "native"
    if word == "shadow-strict":
        return word
    raise ValueError(f"SASS_ENGINE_NATIVE={word!r}: want unset, 0/off/false/no (the subprocess), "
                     f"1/on/true/yes (the library) or shadow-strict (both, compared)")


def _identity(path):
    """(stat key, sha256) of the file at `path`."""
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode):        # a FIFO or a device would hang the read below
            raise OSError("not a regular file")
        with open(path, "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
    except OSError as e:
        raise NativeRefusal(f"no readable libsass_engine at {path} ({e}): build it with "
                            f"`make sass-engine-native`, or name one in SASS_ENGINE_NATIVE_LIB") from e
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns), sha


class _Library:
    """The library file this process loaded, with that file's sha256, and its C functions."""

    def __init__(self, path, identity=None):
        """`identity`: the file's (stat key, sha256) when the caller has already read it."""
        self._key, self.sha256 = identity or _identity(path)
        self.path = path
        try:
            lib = ctypes.CDLL(path)
        except OSError as e:
            raise NativeRefusal(f"cannot load libsass_engine at {path}: {e}") from e
        # From here the file is mapped into this process, so a refusal lasts until the process restarts.
        try:
            lib.sass_engine_abi_version.restype = ctypes.c_uint32
            abi = lib.sass_engine_abi_version()
            if abi != ABI_VERSION:
                raise NativeRefusal(f"libsass_engine at {path} speaks C interface {abi}, and this loader "
                                    f"{ABI_VERSION}: rebuild it with `make sass-engine-native`")
            self.check()        # the bytes loaded are the bytes hashed
            p, n, out = ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)
            lib.sass_engine_open_bytes.argtypes = [p, n, out]
            lib.sass_engine_open_bytes.restype = ctypes.c_void_p
            lib.sass_engine_request.argtypes = [ctypes.c_void_p, p, n, ctypes.POINTER(n), out]
            lib.sass_engine_request.restype = ctypes.c_void_p
            lib.sass_engine_close.argtypes = [ctypes.c_void_p]
            lib.sass_engine_close.restype = None
            lib.sass_engine_free_buf.argtypes = [ctypes.c_void_p, n]
            lib.sass_engine_free_buf.restype = None
            lib.sass_engine_free_str.argtypes = [ctypes.c_void_p]
            lib.sass_engine_free_str.restype = None
        except (NativeRefusal, AttributeError) as e:
            if _refused is not None:
                raise           # `check` already refused for good
            _refuse_for_good(f"libsass_engine at {path} was loaded and cannot be used ({e})")
        self.lib = lib

    def check(self):
        """Refuse once the file at the path holds other bytes than the ones this process loaded."""
        try:
            st = os.stat(self.path)
            same = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) == self._key
        except OSError:
            same = False
        if same:
            return
        key, sha = _identity(self.path)
        if sha != self.sha256:
            _refuse_for_good(f"libsass_engine at {self.path} changed on disk since this process loaded "
                             f"it, and the dynamic loader would keep the old code under the new name")
        self._key = key     # touched, same bytes

    def text(self, err):
        """The library's error string at `err`, freed."""
        if not err.value:
            return "no reason given"
        try:
            return ctypes.string_at(err.value).decode("utf-8", "replace")
        finally:
            self.lib.sass_engine_free_str(err.value)


_loaded = None
_refused = None         # why this process can no longer use the library, once it mapped one it must not use
_load_lock = forksafe.fresh(threading.Lock())


def _refuse_for_good(why):
    """Raise NativeRefusal now and at every later `library()` call of this process."""
    global _refused
    _refused = f"{why}; restart the process"
    raise NativeRefusal(_refused)


def _refuse_unpinned(path, sha, want):
    """NativeRefusal unless `want` is None or the library at `path`, whose sha256 is `sha`, is it."""
    if want is not None and sha != want:
        raise NativeRefusal(f"libsass_engine at {path} has sha256 {sha[:12]}, not the pin's library "
                            f"{want[:12]}: beside an engine binary named by SASS_SERVE_BIN or an alias, "
                            "only the pin's library stands in for that binary")


def library(beside=None, want=None):
    """The library this process loaded, loading it at the first call; NativeRefusal when it cannot be
    used, or no longer is the file it was. sass_client passes `beside`, an engine binary named by
    SASS_SERVE_BIN or an alias, and `want`, the pin's sha256 for the library: unless
    SASS_ENGINE_NATIVE_LIB names the file, it is the one beside that binary, and a file whose sha256 is
    not `want` is refused before it is loaded."""
    global _loaded
    named = os.environ.get("SASS_ENGINE_NATIVE_LIB", "").strip()
    chosen = named or (os.path.join(os.path.dirname(beside), _LIB_NAME) if beside else _DEFAULT_LIB)
    # absolute: dlopen looks up a bare name on the library path, not in the folder that was hashed
    path = os.path.abspath(chosen)
    with _load_lock:
        if _refused is not None:
            raise NativeRefusal(_refused)
        if _loaded is None:
            identity = _identity(path)
            _refuse_unpinned(path, identity[1], want)      # before a byte of it is mapped
            _loaded = _Library(path, identity)
    if _loaded.path != path:
        now = "SASS_ENGINE_NATIVE_LIB now names" if named else "this engine's library is"
        raise NativeRefusal(f"this process loaded libsass_engine from {_loaded.path}, and "
                            f"{now} {path}: restart the process")
    _loaded.check()
    _refuse_unpinned(path, _loaded.sha256, want)
    return _loaded


class Engine:
    """One schema's engine inside this process, where sass_client keeps a `sass serve` process. It has
    no process of its own, so `pid` is None, and `poll()` is None while it can answer. In shadow-strict
    mode sass_client puts the `sass serve` process it runs beside the engine in `shadow`."""

    pid = None
    _ptr = None

    def __init__(self, lib, schema):
        self._lib = lib
        self._lock = threading.Lock()
        self.death = None       # why the engine stopped, once a request killed it
        self.shadow = None
        err = ctypes.c_void_p()
        ptr = lib.lib.sass_engine_open_bytes(schema, len(schema), ctypes.byref(err))
        if not ptr:
            raise RuntimeError(f"libsass_engine could not load the schema: {lib.text(err)}")
        self._ptr = ptr

    def poll(self):
        if self._ptr is None or (self.shadow is not None and self.shadow.poll() is not None):
            return 0
        return None

    def call(self, text):
        """The reply lines, each ending in a newline, to the request lines in `text`. When a request
        kills the engine, the list holds the replies before it, `death` says why, and the engine is
        closed: sass_client then treats it as a server that died."""
        data = text.encode()
        out_len, err = ctypes.c_size_t(), ctypes.c_void_p()
        with self._lock:
            if self._ptr is None:
                return []
            buf = self._lib.lib.sass_engine_request(self._ptr, data, len(data),
                                                     ctypes.byref(out_len), ctypes.byref(err))
            try:
                replies = ctypes.string_at(buf, out_len.value).decode() if buf else ""
            finally:
                self._lib.lib.sass_engine_free_buf(buf, out_len.value)
            if err.value:
                self.death = self._lib.text(err)
                ptr, self._ptr = self._ptr, None
                self._lib.lib.sass_engine_close(ptr)
        # split on "\n" alone: a reply may hold a character str.splitlines also splits on
        return [line + "\n" for line in replies.split("\n")[:-1]]

    def close(self):
        with self._lock:
            ptr, self._ptr = self._ptr, None
            if ptr is not None:
                self._lib.lib.sass_engine_close(ptr)

    def forget(self):
        """In a forked child: drop the engine without its lock, which a parent thread may have held at
        the fork, and without a call into the library. Its memory stays with the child."""
        self._ptr = None
        self._lock = threading.Lock()

    def __del__(self):
        if self._ptr is not None:
            self.close()
