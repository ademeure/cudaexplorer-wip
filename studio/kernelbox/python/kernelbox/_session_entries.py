"""Per-kernel entries, worker-side pointer descriptors, and one-shot/watch helpers for KernelSession."""

import os

import torch
from rsi_core.mathmode import math_mode

from ._display import _BOLD, _CYAN, _DIM, _GREEN, _RED, _YELLOW, _log, _preview
from ._per_kernel import expand_per_kernel
from ._spec_parse import _parse_spec_string
from ._tma import _TMADescBuilder
from ._verify import _verify, verdict_word
from .param_packing import WorkerPtr, _ParamRef


def _resolve_inputs(inputs, n, dtype):
    """Tensors, lists or spec strings (with per-buffer dtype/n) -> CUDA tensors."""
    from .data_spec import from_spec
    resolved = []
    for inp in inputs:
        if isinstance(inp, torch.Tensor):
            if not inp.is_cuda:
                inp = inp.cuda()
            resolved.append(inp)
        elif isinstance(inp, str):
            spec, buf_dt, buf_n = _parse_spec_string(inp, dtype, n)
            resolved.append(from_spec(spec, dtype=buf_dt, n=buf_n, device="cuda"))
        elif isinstance(inp, (list, tuple)):
            resolved.append(torch.tensor(inp, dtype=dtype, device="cuda"))
        else:
            resolved.append(torch.tensor([inp], dtype=dtype, device="cuda").expand(n))
    return resolved


# Per-kernel entry state. Each key is a session attribute (``_<key>``, but ``kernel_path`` and
# ``default_*`` keep their names) that reads and writes the active kernel's entry.
_KERNEL_DEFAULTS = {
    'kernel_path': None,
    'kernel_source': None,
    'func_name_override': None,
    'defines': None,
    'source_hash': None,
    # the headers the last build read (nvrtc._ReadSet); None: unknown, so the next call rebuilds
    'source_reads': None,
    'cubin': None,
    # the FNV-1a hash of the bytes object held in cubin_hashed (see _active_cubin_hash)
    'cubin_hash': None,
    'cubin_hashed': None,
    'is_cubin': False,
    'detected_name': None,
    'compile_ms': 0.0,
    # the math switches kbox compiled this entry's CUDA source with; None: no NVRTC build
    'built_math': None,
    'triton_fn': None,
    'triton_constexprs': None,
    'triton_mode': False,
    'triton_signature': None,
    'triton_param_types': None,
    'triton_global_scratch_size': 0,
    'triton_profile_scratch_size': 0,
    'triton_scratch_offset': 0,
    'triton_num_warps': 0,
    'triton_shared': 0,
    'kernel_scratch_mib': 0,
    'default_grid': None,
    'default_block': None,
    'default_smem': None,
    'default_out_dtype': None,
}


def _entry_attr(key):
    return key if key == 'kernel_path' or key.startswith('default_') else '_' + key


class _KernelField:
    def __init__(self, key):
        self.key = key
        self.attr = _entry_attr(key)

    def __get__(self, session, owner=None):
        if session is None:
            return self
        kernels = session.__dict__.get("_kernels")
        if kernels is not None and kernels.entries:
            return kernels.entries[kernels.active_kernel_index][self.key]
        # before entries exist (partial init, __new__ sessions) plain attributes serve
        try:
            return session.__dict__[self.attr]
        except KeyError:
            raise AttributeError(self.attr) from None

    def __set__(self, session, value):
        kernels = session.__dict__.get("_kernels")
        if kernels is not None and kernels.entries:
            kernels.entries[kernels.active_kernel_index][self.key] = value
        else:
            session.__dict__[self.attr] = value


def _require_one_source(kernel_path, kernel_source, triton_fn):
    provided = [name for name, value in (("kernel_path", kernel_path),
                                         ("kernel_source", kernel_source),
                                         ("triton_fn", triton_fn)) if value is not None]
    if not provided:
        raise ValueError(
            "KernelSession requires exactly one of kernel_path, "
            "kernel_source, or triton_fn — all three are None. "
            "Pass one: kernel_path='add.cu', kernel_source=<str|bytes>, "
            "or triton_fn=my_triton_jit_function.")
    if len(provided) > 1:
        raise ValueError(
            "KernelSession accepts exactly one of kernel_path, "
            f"kernel_source, or triton_fn — got {provided!r}. "
            "These are mutually exclusive; drop the ones you don't need.")


def _apply_triton_meta(entry, meta, user_scratch_mib):
    """A Triton compile's metadata on its entry: param types, warps and shared memory as launch
    defaults, and its global/profile scratch on top of the user's scratch MiB."""
    entry['triton_mode'] = True
    entry['triton_param_types'] = meta.get('param_types')
    entry['triton_num_warps'] = meta.get('num_warps', 4)
    entry['triton_shared'] = meta.get('shared', 0)
    entry['triton_global_scratch_size'] = meta.get('global_scratch_size', 0)
    entry['triton_profile_scratch_size'] = meta.get('profile_scratch_size', 0)
    entry['triton_scratch_offset'] = meta.get('scratch_offset', 0)
    scratch_bytes = entry['triton_global_scratch_size'] + entry['triton_profile_scratch_size']
    if scratch_bytes > 0:
        entry['kernel_scratch_mib'] = user_scratch_mib + (scratch_bytes + (1 << 20) - 1) // (1 << 20)
    if entry.get('default_block') is None or entry['default_block'] == 0:
        entry['default_block'] = entry['triton_num_warps'] * meta.get('warp_size', 32)
    if entry.get('default_smem') is None or entry['default_smem'] == 0:
        entry['default_smem'] = entry['triton_shared']


def _pool_for_count(worker_pool, gpu_count):
    """``worker_pool`` when its workers were made for ``gpu_count`` devices, else None. A pooled
    worker holds contexts (and arena replicas) for its pool's count (KernelWorkerPool.gpu_count),
    and every item of a Modal batch runs on one count, so a pool of another count goes unused."""
    return worker_pool if getattr(worker_pool, "gpu_count", 1) == gpu_count else None


class _EntriesMixin:
    """Per-kernel entries, worker pointers, and one-shot/watch runners."""

    # -- per-kernel entries ---------------------------------------------------------------------

    def _make_kernel_entries(self, kernel_path=None, kernel_source=None, triton_fn=None,
                             func_name=None, defines=None, grid=None, block=None,
                             smem=None, out_dtype=None, triton_constexprs=None):
        source_value = next(v for v in (kernel_path, kernel_source, triton_fn) if v is not None)
        count = len(source_value) if isinstance(source_value, (list, tuple)) else 1
        values = {
            'kernel_path': kernel_path, 'kernel_source': kernel_source,
            'triton_fn': triton_fn, 'func_name_override': func_name,
            'defines': defines, 'default_grid': grid, 'default_block': block,
            'default_smem': smem, 'default_out_dtype': out_dtype,
            'triton_constexprs': triton_constexprs or {},
        }
        # only lists are per-kernel; a tuple stays one grid/block value. A length refusal names the
        # argument: the entry key without its default_ prefix or _override suffix.
        columns = {key: expand_per_kernel(value, count,
                                          key.removeprefix('default_').removesuffix('_override'))
                   for key, value in values.items()}
        entries = []
        for i in range(count):
            entry = dict(_KERNEL_DEFAULTS)
            entry.update((key, column[i]) for key, column in columns.items())
            if entry['kernel_path'] is not None:
                entry['kernel_path'] = os.path.abspath(entry['kernel_path'])
            entry['triton_constexprs'] = entry['triton_constexprs'] or {}
            entry['triton_mode'] = entry['triton_fn'] is not None
            entry['kernel_scratch_mib'] = self._user_scratch_mib
            entries.append(entry)
        return entries

    def _entry_value(self, index, key):
        return self._entries[index][key]

    def _entry_func_name(self, index):
        entry = self._entries[index]
        return entry['func_name_override'] or entry['detected_name']

    def _select_kernel(self, index):
        if index != self._active_kernel_index:
            self._entries[index]  # an invalid index refuses (IndexError) before selection
            self._active_kernel_index = index

    @property
    def kernel_count(self):
        return len(self._entries)

    @property
    def kernels(self):
        return list(self._kernel_handles)

    @property
    def kernel_paths(self):
        return [entry['kernel_path'] for entry in self._entries
                if entry['kernel_path'] is not None]

    @property
    def func_name(self):
        return self._func_name_override or self._detected_name

    @property
    def math(self):
        """The active kernel's build math ``{mode, flags, opt_out?}`` (rsi_core.mathmode),
        or None when kbox compiled no CUDA source for it (cubin, PTX, Triton, a pre-step)."""
        try:
            flags = self._built_math
        except (KeyError, AttributeError):      # an entry from before the field
            return None
        return None if flags is None else math_mode(flags, opt_out='math="ieee"')

    def _math_note(self, opt_out='math="ieee"'):
        """`` (math: fast, opt out: ...)`` for a compile line; empty with no CUDA build."""
        rec = self.math
        if rec is None:
            return ""
        return f" (math: {rec['mode']}" + (f", opt out: {opt_out})" if "opt_out" in rec
                                           else ")")

    @property
    def num_outputs(self):
        if isinstance(self._raw_outputs, int):
            return self._raw_outputs
        return len(self._raw_outputs)

    def set_outputs(self, outputs):
        """Update output specs for a reused session before rebinding a new item's layout."""
        self._raw_outputs = outputs
        self._clear_output_cache()

    # -- worker-side pointers for params=[] -----------------------------------------------------

    def _make_worker_ptr(self, kind, index=None):
        if kind == 'scratch':
            value = self._scratch_va
        elif kind == 'input':
            value = self._worker_vas[index] if index < len(self._worker_vas) else 0
        elif kind == 'output':
            offset = self._persistent_num_inputs + index
            value = self._worker_vas[offset] if offset < len(self._worker_vas) else 0
        else:
            value = 0
        return WorkerPtr(value, kind=kind, index=index)

    @property
    def scratch_ptr(self):
        return self._make_worker_ptr('scratch')

    @property
    def input_ptrs(self):
        return tuple(self._make_worker_ptr('input', i)
                     for i in range(self._persistent_num_inputs))

    @property
    def output_ptrs(self):
        count = self._persistent_num_outputs or self.num_outputs
        return tuple(self._make_worker_ptr('output', i) for i in range(count))

    def in_ptr(self, index=0):
        """A lazy worker-side VA of input chunk ``index`` for ``params=[]``."""
        return _ParamRef('input', index)

    def out_ptr(self, index=0):
        """A lazy worker-side VA of output chunk ``index`` for ``params=[]``."""
        return _ParamRef('output', index)

    def tma_desc(self, index, shape, box_shape, dtype=None,
                 strides=None, elem_strides=None, kind='input',
                 swizzle=0, l2_promo=0, oob_fill=0, interleave=0,
                 offset=0):
        """A lazy TMA descriptor for ``params=[]``, encoded at launch from the
        worker-side VA of chunk ``index`` of ``kind`` ('input', 'output',
        'scratch').

        ``shape`` and ``box_shape`` are innermost-first: a row-major [M, N]
        tensor with 32x64 tiles is ``shape=(N, M), box_shape=(64, 32)``.
        ``strides`` are rank-1 byte strides (default contiguous). ``offset``
        is where the tensor starts in its chunk, a multiple of 16 (32 with
        INTERLEAVE_32B), so several maps can share one chunk."""
        if dtype is None:
            dtype = torch.float32
        # an unknown kind or negative index must not silently select another buffer's VA
        if kind not in ("input", "output", "scratch"):
            raise ValueError(
                f"Unknown tma_desc kind: {kind!r}. Valid (lowercase, "
                "case-sensitive): 'input', 'output', 'scratch'.")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(
                f"tma_desc index must be a non-negative int, got {index!r}")
        return _TMADescBuilder(
            kind=kind, index=index, dtype=dtype,
            shape=shape, box_shape=box_shape,
            strides=strides, elem_strides=elem_strides,
            swizzle=swizzle, l2_promo=l2_promo,
            oob_fill=oob_fill, interleave=interleave,
            offset=offset,
        )

    def _call_kernel(self, index, *inputs, **kw):
        self._select_kernel(index)
        return self._launch_active(*inputs, **kw)

    # -- one-shot and watch ---------------------------------------------------------------------

    def run(self, *inputs, n=None, ref=None, atol=1e-5, rtol=1e-5,
            quiet=False, **kw):
        """Run the kernel once, optionally verify and print it -> output tensor(s)."""
        self._require_one_kernel()
        recompiled = self._recompile_cubin()
        if recompiled and self._compile_ms > 0 and not quiet:
            # a kernel_source or Triton session has no path: name its function
            what = os.path.basename(self.kernel_path) if self.kernel_path else self.func_name
            _log(f"Compiled {what} in {self._compile_ms:.1f}ms{self._math_note()}", _CYAN)

        result = self(*inputs, n=n, **kw)
        outputs = result if isinstance(result, tuple) else (result,)

        if not quiet:
            nn = n or (inputs[0].numel() if inputs else "?")
            _log(f"Launched {self.func_name}: n={nn}, "
                 f"time={self._launch_ms:.2f}ms", _DIM)
            for i, out in enumerate(outputs):
                _log(f"  output[{i}]: {_preview(out)}", _DIM)

        if ref is not None:
            covered = []
            ok, msg = _verify(outputs, ref, list(inputs), atol=atol, rtol=rtol, coverage=covered)
            if not quiet:
                word = verdict_word(ok, all(covered))
                color = _RED if not ok else _GREEN if word == "PASS" else _YELLOW
                _log(f"{word}: {msg}", color + _BOLD)
            if not ok:
                raise AssertionError(f"Verification failed: {msg}")
        return result

    def watch(self, *inputs, ref=None, interval=0.3, n=None, atol=1e-5,
              rtol=1e-5, **kw):
        """Re-run on every change of the kernel file (polling every ``interval``
        seconds) until Ctrl+C; :func:`iterate` watches several files."""
        if self.kernel_count != 1 or self.kernel_path is None:
            raise RuntimeError(
                "watch() only supports a single file-backed kernel session")
        _log(f"Watching {os.path.basename(self.kernel_path)} "
             f"(Ctrl+C to stop)", _YELLOW + _BOLD)
        print()
        self._watch_run(inputs, ref=ref, n=n, atol=atol, rtol=rtol, **kw)

        from ._file_watch import _Watcher
        try:
            # interval is a documented poll contract: never inotify here
            with _Watcher([self.kernel_path], interval=interval,
                          force_poll=True) as watcher:
                while True:
                    watcher.wait()
                    print()
                    _log("File changed, recompiling...", _YELLOW)
                    self._watch_run(inputs, ref=ref, n=n, atol=atol,
                                    rtol=rtol, **kw)
        except KeyboardInterrupt:
            print()
            _log("Stopped.", _DIM)

    def _watch_run(self, inputs, **kw):
        try:
            self.run(*inputs, **kw)
        except Exception as e:
            _log(f"ERROR: {e}", _RED + _BOLD)
