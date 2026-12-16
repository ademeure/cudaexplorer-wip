"""Planner pointer metadata, argument binding and wire serialization.

These helpers run with stdlib and numpy only. Keep them free of future
imports: hardened planners may splice them into an existing child script.
"""
import base64

import numpy as np


class _Ptr(int):
    """Integer pointer with kind/index/offset metadata preserved by arithmetic."""

    def __new__(cls, value, kind, index=None, offset=0):
        obj = int.__new__(cls, value)
        obj.kind, obj.index, obj.offset = kind, index, offset
        return obj

    def _with_offset(self, delta):
        # type(self), so param_packing.WorkerPtr keeps its type through arithmetic.
        return type(self)(int(self) + delta, self.kind, self.index,
                          self.offset + delta)

    def __add__(self, other):
        if isinstance(other, int):
            return self._with_offset(other)
        return int.__add__(self, other)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, int):
            return self._with_offset(-other)
        return int.__sub__(self, other)


class _TMADescBuilder:
    """Serializable TMA descriptor, close enough to CuTeDSL's that launch_plan.resolve_param
    rebuilds the real one on the GPU side."""

    __slots__ = (
        "kind", "index", "dtype", "shape", "box_shape", "strides",
        "elem_strides", "swizzle", "l2_promo", "oob_fill", "interleave",
        "offset",
    )

    def __init__(self, kind, index, dtype, shape, box_shape,
                 strides=None, elem_strides=None, swizzle=0,
                 l2_promo=0, oob_fill=0, interleave=0, offset=0):
        self.kind = kind
        self.index = index
        # Byte offset of the tensor in its buffer, alignment-checked on the GPU side. The wire
        # omits a zero offset, so a missing (None) offset must not read as 0.
        if isinstance(offset, bool) or not isinstance(offset, int) \
                or offset < 0:
            raise ValueError(f"tma_desc 'offset' must be a non-negative int "
                             f"(bytes into the buffer), got {offset!r}")
        self.offset = offset
        # Stored as given; _ser_param strips "torch." so Modes A and E emit the same wire.
        self.dtype = dtype
        self.shape = tuple(shape)
        self.box_shape = tuple(box_shape)
        self.strides = tuple(strides) if strides is not None else None
        self.elem_strides = (tuple(elem_strides)
                              if elem_strides is not None else None)
        self.swizzle = swizzle
        self.l2_promo = l2_promo
        self.oob_fill = oob_fill
        self.interleave = interleave


class _KernelHandle:
    """Kernel handle with kind and default grid/block/smem, the same in Modes A and E."""

    __slots__ = ("_index", "func_name", "kind", "default_grid",
                 "default_block", "default_smem", "_input_ptrs",
                 "_output_ptrs", "_scratch_ptr")

    def __init__(self, desc, in_ptrs, out_ptrs, scratch):
        self._index = desc["index"]
        self.func_name = desc.get("func_name")
        self.kind = desc.get("kind")
        self.default_grid = desc.get("default_grid")
        self.default_block = desc.get("default_block")
        self.default_smem = desc.get("default_smem")
        self._input_ptrs = in_ptrs
        self._output_ptrs = out_ptrs
        self._scratch_ptr = scratch

    def in_ptr(self, i=0):
        return self._input_ptrs[i]

    def out_ptr(self, i=0):
        return self._output_ptrs[i]

    @property
    def scratch_ptr(self):
        return self._scratch_ptr

    def tma_desc(self, index, shape, box_shape, dtype=None, strides=None,
                 elem_strides=None, kind="input", swizzle=0, l2_promo=0,
                 oob_fill=0, interleave=0, offset=0):
        # A str dtype keeps the planner container torch-free.
        if dtype is None:
            dtype = "float32"
        elif not isinstance(dtype, str):
            dtype = str(dtype).replace("torch.", "")
        return _TMADescBuilder(
            kind=kind, index=index, dtype=dtype, shape=shape,
            box_shape=box_shape, strides=strides,
            elem_strides=elem_strides, swizzle=swizzle,
            l2_promo=l2_promo, oob_fill=oob_fill,
            interleave=interleave, offset=offset,
        )


def _read_ptr(d):
    """A ``_Ptr`` from its dict, by ``idx`` or the legacy ``index``."""
    idx = d.get("idx", d.get("index"))
    return _Ptr(d["value"], kind=d["ptr"],
                index=idx, offset=d.get("offset", 0))


# the isolated path's words for a parameter kernel_mode() may not ask for
_UNKNOWN_PARAM = "kernel_mode() requires unknown parameter {name!r}. Supported: {supported}"


def _bind_kernel_mode_kwargs(kernel_mode_fn, kernels, scratch_ptr,
                             input_ptrs, output_ptrs, inputs_meta,
                             outputs_meta, n, error_cls=TypeError, unknown=_UNKNOWN_PARAM):
    """kernel_mode()'s keyword arguments by parameter name; an unknown required parameter raises
    ``error_cls`` with ``unknown`` formatted (``name``, ``supported``)."""
    import inspect

    values = {
        "kernels": kernels, "scratch_ptr": scratch_ptr,
        "input_ptrs": input_ptrs, "output_ptrs": output_ptrs,
        "input_meta": inputs_meta, "inputs_meta": inputs_meta,
        "output_meta": outputs_meta, "outputs_meta": outputs_meta, "n": n,
    }
    kwargs = {}
    for name, param in inspect.signature(kernel_mode_fn).parameters.items():
        if name == "kernel":
            kwargs[name] = kernels if len(kernels) > 1 else kernels[0]
        elif name in values:
            kwargs[name] = values[name]
        elif (param.default is inspect.Parameter.empty
                and param.kind not in (inspect.Parameter.VAR_POSITIONAL,
                                       inspect.Parameter.VAR_KEYWORD)):
            raise error_cls(unknown.format(name=name, supported=sorted(set(values) | {"kernel"})))
    return kwargs


def _ser_param(p):
    """Serialize pointers, TMA descriptors, numpy scalars, bools, bytes or pack tuples; plain
    scalars refuse with guidance."""
    if isinstance(p, _Ptr):
        # "idx": launch_plan rejects the deprecated "index", which
        # failed every isolated submission.
        return {"ptr": p.kind, "idx": p.index,
                "offset": p.offset, "value": int(p)}
    if isinstance(p, _TMADescBuilder):
        # _resolve_dtype knows only bare names.
        dtype_str = (p.dtype if isinstance(p.dtype, str)
                     else str(p.dtype)).replace("torch.", "")
        d = {
            "kind": p.kind,
            "index": p.index,
            "dtype": dtype_str,
            "shape": list(p.shape),
            "box_shape": list(p.box_shape),
            "strides": (list(p.strides) if p.strides is not None else None),
            "elem_strides": (list(p.elem_strides)
                              if p.elem_strides is not None else None),
            "swizzle": p.swizzle,
            "l2_promo": p.l2_promo,
            "oob_fill": p.oob_fill,
            "interleave": p.interleave,
        }
        if p.offset:
            # Omitted at 0, so a base map keeps its old wire form.
            d["offset"] = p.offset
        return {"tma_desc": d}
    if isinstance(p, np.generic):
        return {"scalar": str(p.dtype), "value": p.item()}
    if isinstance(p, bool):
        return {"scalar": "bool", "value": p}
    if isinstance(p, bytes):
        # Bytes params cap at 16 MiB.
        _MAX_BYTES = 16 * 1024 * 1024
        if len(p) > _MAX_BYTES:
            raise ValueError(
                f"bytes param too large: {len(p)} bytes "
                f"(max {_MAX_BYTES}). Move large buffers to a "
                "pointer (kernel.in_ptr/out_ptr) or scratch.")
        return {"bytes": base64.b64encode(p).decode("ascii")}
    if isinstance(p, tuple) and len(p) == 2:
        return {"pack": p[0], "value": p[1]}
    # Plain int/float/str is the common footgun (``42`` for ``np.uint32(42)``): name the fix.
    raise TypeError(
        f"Unsupported kernel_mode param: {type(p).__name__}={p!r}. "
        "Wrap scalars via numpy (np.uint32(42), np.float32(1.5)), "
        "pointers via kernel.in_ptr(i) / out_ptr(i), bytes via a "
        "raw bytes literal, or pack via (fmt, value) 2-tuple.")


def _ser_step(s):
    """Serialize a kernel handle or step through a strict whitelist, refusing malformed
    geometry, flags and params before JSON; cooperative launch is never dropped."""
    if isinstance(s, _KernelHandle):
        s = {"kernel": s}
    if not isinstance(s, dict):
        raise TypeError(
            f"kernel_mode() step must be a dict or _KernelHandle, "
            f"got {type(s).__name__}")
    k = s.get("kernel")
    if not isinstance(k, (_KernelHandle, int)):
        raise TypeError(
            f"step['kernel'] must be a kernel handle or int index, "
            f"got {type(k).__name__}={k!r}. Did you forget 'kernel' "
            "in your kernel_mode() return step?")
    ki = k._index if isinstance(k, _KernelHandle) else int(k)
    out = {"kernel": ki, "sync": bool(s.get("sync", False))}
    # Refuse bad types here with a field name, not as a cryptic
    # TypeError in the child's json.dumps.
    _MAX_DIM = 2**31 - 1  # CUDA's grid/block dim bound
    for key in ("grid", "block"):
        if s.get(key) is not None:
            v = s[key]
            if isinstance(v, int):
                if not (0 <= v <= _MAX_DIM):
                    raise ValueError(
                        f"step[{key!r}]={v} out of CUDA range "
                        f"[0, {_MAX_DIM}]")
                out[key] = v
            elif isinstance(v, (list, tuple)) and len(v) <= 3:
                coerced = []
                for i, x in enumerate(v):
                    if not isinstance(x, int) or isinstance(x, bool):
                        raise ValueError(
                            f"step[{key!r}][{i}] must be int, "
                            f"got {type(x).__name__}={x!r}")
                    if not (0 <= x <= _MAX_DIM):
                        raise ValueError(
                            f"step[{key!r}][{i}]={x} out of CUDA "
                            f"range [0, {_MAX_DIM}]")
                    coerced.append(x)
                out[key] = tuple(coerced)
            else:
                raise ValueError(
                    f"step[{key!r}] must be int or tuple/list of "
                    f"≤3 ints, got {type(v).__name__}={v!r}")
    for key in ("smem", "n"):
        if s.get(key) is not None:
            v = s[key]
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(
                    f"step[{key!r}] must be int, got "
                    f"{type(v).__name__}={v!r}")
            out[key] = v
    # ``cooperative`` must be serialized: the whitelist drops unlisted keys, and a dropped one
    # turns every this_grid().sync() into a no-op with a plausible wrong answer.
    for key in ("clear_outputs", "cooperative"):
        if s.get(key) is not None:
            v = s[key]
            if not isinstance(v, bool):
                raise ValueError(
                    f"step[{key!r}] must be bool, got "
                    f"{type(v).__name__}={v!r}")
            out[key] = v
    # Refuse generators rather than consume them.
    _MAX_PARAMS = 256
    for key in ("params", "extra_params"):
        if s.get(key) is not None:
            v = s[key]
            if not isinstance(v, (list, tuple)):
                raise TypeError(
                    f"step[{key!r}] must be list or tuple, got "
                    f"{type(v).__name__}")
            if len(v) > _MAX_PARAMS:
                raise ValueError(
                    f"step[{key!r}] too long: {len(v)} "
                    f"(max {_MAX_PARAMS}). Pack related scalars "
                    "into a struct or move bulk data to a pointer.")
            out[key] = [_ser_param(p) for p in v]
    return out
