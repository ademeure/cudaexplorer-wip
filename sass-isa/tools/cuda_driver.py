#!/usr/bin/env python3
"""Minimal in-process CUDA Driver API wrapper (ctypes -> libcuda) for the value-trace
injector: allocate a side buffer, learn its device address, patch a cubin with that
address baked in, load the patched bytes, launch, and read the buffer back — all in one
process. Explicit argtypes so 64-bit device pointers / sizes are never truncated.
"""
import ctypes as C

_lib = C.CDLL("libcuda.so.1")
CUdeviceptr = C.c_ulonglong


class CudaError(Exception):
    pass


def _check(res):
    if res != 0:
        s = C.c_char_p()
        _lib.cuGetErrorString(res, C.byref(s))
        raise CudaError(f"CUDA driver error {res}: {s.value.decode() if s.value else '?'}")


# argtypes (only what we use), so ctypes marshals 64-bit values correctly
_lib.cuInit.argtypes = [C.c_uint]
_lib.cuDeviceGet.argtypes = [C.POINTER(C.c_int), C.c_int]
_lib.cuCtxCreate_v2.argtypes = [C.POINTER(C.c_void_p), C.c_uint, C.c_int]
_lib.cuCtxDestroy_v2.argtypes = [C.c_void_p]
_lib.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
_lib.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
_lib.cuMemAlloc_v2.argtypes = [C.POINTER(CUdeviceptr), C.c_size_t]
_lib.cuMemFree_v2.argtypes = [CUdeviceptr]
_lib.cuMemsetD8_v2.argtypes = [CUdeviceptr, C.c_ubyte, C.c_size_t]
_lib.cuMemcpyHtoD_v2.argtypes = [CUdeviceptr, C.c_void_p, C.c_size_t]
_lib.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, CUdeviceptr, C.c_size_t]
_lib.cuLaunchKernel.argtypes = [C.c_void_p, C.c_uint, C.c_uint, C.c_uint,
                                C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                                C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)]
_lib.cuCtxSynchronize.argtypes = []
_lib.cuGetErrorString.argtypes = [C.c_int, C.POINTER(C.c_char_p)]


class Cuda:
    def __init__(self, ordinal=0):
        _check(_lib.cuInit(0))
        dev = C.c_int()
        _check(_lib.cuDeviceGet(C.byref(dev), ordinal))
        self.dev = dev.value
        ctx = C.c_void_p()
        _check(_lib.cuCtxCreate_v2(C.byref(ctx), 0, self.dev))
        self.ctx = ctx

    def mem_alloc(self, size):
        d = CUdeviceptr()
        _check(_lib.cuMemAlloc_v2(C.byref(d), size))
        return d.value

    def memset_d8(self, dptr, value, size):
        _check(_lib.cuMemsetD8_v2(dptr, value, size))

    def htod(self, dptr, data):
        b = (C.c_char * len(data)).from_buffer_copy(data)
        _check(_lib.cuMemcpyHtoD_v2(dptr, b, len(data)))

    def dtoh(self, dptr, size):
        b = (C.c_char * size)()
        _check(_lib.cuMemcpyDtoH_v2(b, dptr, size))
        return bytes(b)

    def load_module(self, cubin_bytes):
        mod = C.c_void_p()
        b = (C.c_char * len(cubin_bytes)).from_buffer_copy(cubin_bytes)
        _check(_lib.cuModuleLoadData(C.byref(mod), b))
        return mod

    def get_function(self, mod, name):
        f = C.c_void_p()
        _check(_lib.cuModuleGetFunction(C.byref(f), mod, name.encode()))
        return f

    def launch(self, func, grid, block, params, shared=0):
        """params: list of ctypes value objects (e.g. CUdeviceptr(ptr), c_int(n))."""
        n = len(params)
        arr = (C.c_void_p * n)()
        for i, p in enumerate(params):
            arr[i] = C.cast(C.byref(p), C.c_void_p)
        gx, gy, gz = grid
        bx, by, bz = block
        _check(_lib.cuLaunchKernel(func, gx, gy, gz, bx, by, bz, shared, None, arr, None))

    def sync(self):
        _check(_lib.cuCtxSynchronize())

    def destroy(self):
        # An illegal-instruction (715) launch invalidates the whole context; a fresh
        # context per trial is the only way to get uncontaminated pass/fail data.
        _lib.cuCtxDestroy_v2(self.ctx)

    def free(self, dptr):
        _check(_lib.cuMemFree_v2(dptr))
