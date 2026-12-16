"""Request-local grouped execution and one dispatch's owning seed scope."""
from contextvars import ContextVar
import os
import sys
import threading

_SESSION_OPT = ContextVar("kbox_gpu_session_opt", default=None)
_SEED_SCOPE = ContextVar("kbox_dispatch_seed_scope", default=None)
_CLOSED = object()


def _canonical_var(name):
    # Bootstrap may import this file twice; writer and reader must share a variable.
    var = getattr(sys.modules.get("kernelbox.gpu_session"), name, None)
    return var if var is not None else globals()[name]


def set_session_opt(value):
    if value is not None and not isinstance(value, bool):
        raise ValueError("session must be true, false or absent")
    return _canonical_var("_SESSION_OPT").set(value)


def reset_session_opt(token):
    try:
        _canonical_var("_SESSION_OPT").reset(token)
    except Exception:
        pass


def local_batch_session_requested():
    opt = _canonical_var("_SESSION_OPT").get()
    return opt if opt is not None else os.environ.get("KBOX_LOCAL_BATCH_SESSION", "0") in ("1", "on")


class DispatchSeedScope:
    def __init__(self, items):
        self.items = list(items)
        self._memo = None
        self._lock = threading.Lock()

    @property
    def memo(self):
        return None if self._memo is _CLOSED else self._memo

    def memo_for(self, build):
        with self._lock:
            if self._memo is _CLOSED:
                raise RuntimeError("dispatch seed scope is closed")
            if self._memo is None:
                self._memo = build(self.items)
                if self._memo is not None:
                    self.items = []
            return self._memo

    def release_device(self):
        with self._lock:
            if self.memo is not None:
                self.memo.device.clear()

    def close(self):
        with self._lock:
            memo, self._memo = self.memo, _CLOSED
            self.items = []
            if memo is not None:
                memo.release()


def open_seed_scope(items):
    scope = DispatchSeedScope(items)
    return scope, _canonical_var("_SEED_SCOPE").set(scope)


def close_seed_scope(opened):
    scope, token = opened
    try:
        scope.close()
    finally:
        try:
            _canonical_var("_SEED_SCOPE").reset(token)
        except Exception:
            pass


def current_seed_scope():
    return _canonical_var("_SEED_SCOPE").get()
