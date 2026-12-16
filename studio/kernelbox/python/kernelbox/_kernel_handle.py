"""A callable view of one kernel in a multi-kernel KernelSession, delegating everything to the
session."""
from __future__ import annotations


class _KernelHandle:
    __slots__ = ('_session', '_index')

    def __init__(self, session, index):
        self._session = session
        self._index = index

    def __call__(self, *inputs, **kw):
        return self._session._call_kernel(self._index, *inputs, **kw)

    @property
    def func_name(self):
        return self._session._entry_func_name(self._index)

    @property
    def compile_ms(self):
        return self._session._entry_value(self._index, 'compile_ms')

    @property
    def scratch_va(self):
        return self._session.scratch_va

    @property
    def scratch_ptr(self):
        return self._session.scratch_ptr

    def in_ptr(self, index=0):
        return self._session.in_ptr(index)

    def out_ptr(self, index=0):
        return self._session.out_ptr(index)

    def gpu_id(self, dtype="uint32"):
        return self._session.gpu_id(dtype)

    def num_gpu(self, dtype="uint32"):
        return self._session.num_gpu(dtype)

    def tma_desc(self, *args, **kwargs):
        return self._session.tma_desc(*args, **kwargs)

    def sync(self):
        return self._session.sync()

    def start_timing(self, sync=False):
        return self._session.start_timing(sync=sync)

    def end_timing(self, sync=True):
        return self._session.end_timing(sync=sync)

    def l2_flush(self, *args, **kwargs):
        return self._session.l2_flush(*args, **kwargs)

    def zero_scratch(self):
        return self._session.zero_scratch()
