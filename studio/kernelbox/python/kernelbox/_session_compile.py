"""Loading, compiling and naming a KernelSession's kernels: CUDA source, cubins,
PTX and triton."""
from __future__ import annotations

import hashlib
import inspect
import os
import re
import time

from ._compile_helpers import _cubin_entry_names, _detect_func_name, kernel_name_hint
from ._display import _CYAN, _log
from .nvrtc import (_ReadSet, _cache_reads_valid, _compile_to_cubin, _current_jail_tag,
                    _make_define_header, _merged_reads, _ptx_to_cubin_via_ptxas, _reads_current,
                    _reads_of_builds, _scanned_reads, resolve_math)
from ._runtime_paths import _ensure_library_path_has_cuda_stubs


class _CompileMixin:
    """Kernel loading, compiling and name detection."""

    def _read_source(self):
        if self._kernel_source is not None:
            return self._kernel_source
        try:
            return open(self.kernel_path).read()
        except FileNotFoundError as exc:
            # a bare FileNotFoundError from open() gives no context
            raise FileNotFoundError(
                f"kernel source file not found: {self.kernel_path!r} "
                f"(resolved from cwd={os.getcwd()!r}). Pass an "
                "absolute path, or call with kernel_source=<str> to "
                "skip file I/O.") from exc

    def _detect_name_with_fallback(self, source):
        name = self._func_name_override or _detect_func_name(source)
        if name is None and self.kernel_path is None:
            raise ValueError(
                "Cannot auto-detect kernel function name from inline source.\n"
                "  Either add: extern \"C\" __global__ void name(...)\n"
                "  Or pass func_name='your_kernel' explicitly.")
        return name or os.path.splitext(os.path.basename(self.kernel_path))[0]

    def _load_binary_source(self, data, ext=None):
        """Load cubin or PTX bytes (raw, or from a file) under their name policies."""
        h = hashlib.md5(data).hexdigest()
        if h == self._source_hash:
            return False
        # assembled before any state changes, so a refusal (a toolkit epoch's ptxas rejecting the
        # PTX) leaves the last good build loaded and the next edit back to it recompiles
        cubin = _ptx_to_cubin_via_ptxas(data) if ext == '.ptx' else None
        self._cubin = data
        self._is_cubin = ext == '.cubin' if ext else data[:4] == b'\x7fELF'
        if cubin is not None:
            # the pinned host ptxas: a newer PTX may exceed the driver JIT
            self._cubin, self._is_cubin = cubin, True
        if ext and self._func_name_override:
            self._detected_name = self._func_name_override
        elif not self._func_name_override:
            if ext is None and self._is_cubin:
                entries = _cubin_entry_names(data)
                if len(entries) != 1:
                    raise ValueError(
                        f"Cannot auto-detect function name from raw cubin"
                        f" ({len(entries)} entry points found).\n"
                        f"  Pass func_name='your_kernel' explicitly.")
                self._detected_name = entries[0]
            else:
                match = re.search(rb'\.entry\s+(\w+)', data) if ext != '.cubin' else None
                if match:
                    self._detected_name = match.group(1).decode()
                elif ext:
                    self._detected_name = os.path.splitext(
                        os.path.basename(self.kernel_path))[0]
        self._source_hash = h
        self._compile_ms = 0
        self._built_math = None          # bytes kbox did not compile
        if ext:
            _log(f"Loaded {ext[1:].upper()} {os.path.basename(self.kernel_path)}: "
                 f"func={self._detected_name}, {len(data)} bytes", _CYAN)
        return True

    def _recompile_cubin(self, input_tensors=None, out_specs=None,
                          params=None):
        """Reload the source and compile; True when it recompiled."""
        # precompiled bytes win over Triton JIT
        if isinstance(self._kernel_source, bytes):
            return self._load_binary_source(self._kernel_source)

        if self._triton_mode:
            return self._compile_triton(input_tensors, out_specs, params)

        ext = os.path.splitext(self.kernel_path)[1].lower() if self.kernel_path else ''
        if ext in ('.cubin', '.ptx'):
            with open(self.kernel_path, 'rb') as source_file:
                return self._load_binary_source(source_file.read(), ext)

        source = self._read_source()
        h = hashlib.md5(source.encode()).hexdigest()
        # the same text is the same kernel only while every header the last build read is unchanged
        # and the active include jail mode still matches the build.
        reads_cur = getattr(self, "_source_reads", _ReadSet.EMPTY)
        jail_cur = _current_jail_tag(self.kernel_path)
        if (h == self._source_hash
                and getattr(self, "_source_jail_tag", None) == jail_cur
                and _cache_reads_valid(reads_cur, self.kernel_path)):
            return False

        self._detected_name = self._detect_name_with_fallback(source)

        t0 = time.monotonic()
        # a hook returning None lets NVRTC compile; a raise refuses, with no fallback
        hook = getattr(self, "_prebuilt_cubin_hook", None)
        # a __new__-built session (tests) has no math: the product default, fast
        math_flags = getattr(self, "_math_flags", None)
        started_ns = time.time_ns()
        pre_reads = None
        if hook and self.kernel_path and getattr(hook, "prebuilds", lambda _s: True)(source):
            # A pre-step builds in another process, where no compile here sees what it read, so
            # its source's includes are scanned first: every look then comes before the build's
            # reads. The inline-SASS CLI compiles a copy in its work directory, where quoted
            # includes are found first.
            from ._inline_sass_prestep import _inline_sass_workdir
            pre_reads = _scanned_reads(_make_define_header(self._defines) + source,
                                       self.kernel_path, started_ns, _inline_sass_workdir())
        with _reads_of_builds() as reads:
            prebuilt = hook(source, self.kernel_path, self._defines) if hook else None
            if prebuilt is not None:
                # a pre-step build: its math is the hook's word (the inline-SASS hook names it)
                self._cubin, self._is_cubin = prebuilt, True
                named = getattr(hook, "math_flags", None)
                self._built_math = list(named) if named is not None else None
                if not reads and self.kernel_path:
                    if pre_reads is not None:
                        pre_reads.settle_later()
                    reads.append(pre_reads)
            else:
                self._cubin, self._is_cubin = _compile_to_cubin(
                    source, self._detected_name, defines=self._defines,
                    source_path=self.kernel_path, math_flags=math_flags)
                self._built_math = list(math_flags) if math_flags is not None \
                    else resolve_math(None)
        self._compile_ms = (time.monotonic() - t0) * 1000
        self._source_hash = h
        self._source_reads = _merged_reads(reads)
        self._source_jail_tag = jail_cur
        self._reconcile_detected_name()
        return True

    def _reconcile_detected_name(self):
        """Reconcile a preprocessor-blind name guess with the cubin's entries: adopt
        a sole entry for a guess; a wrong explicit name refuses."""
        if not self._is_cubin or not self._cubin:
            return          # PTX: no ELF section table to read
        entries = _cubin_entry_names(self._cubin)
        if not entries or self._detected_name in entries:
            return
        guessed = self._func_name_override is None
        if guessed and len(entries) == 1:
            _log(f"entry {self._detected_name!r} is not in the cubin; "
                 f"using its only entry {entries[0]!r}", _CYAN)
            self._detected_name = entries[0]
            return
        if guessed:
            how = "scraped from the source text"
            fix = ("Entry detection reads the raw source before "
                   "preprocessing, so a macro-named kernel scrapes the "
                   "macro. Name the kernel literally, or pass "
                   "func_name='<real name>'.")
        else:
            how, fix = "passed as func_name", "Pass one of the names above."
        # demangled names are diagnostics only; never pick an entry from them
        hint = kernel_name_hint(self._detected_name, entries)
        raise ValueError(
            f"kernel entry {self._detected_name!r} ({how}) is not in the "
            f"compiled cubin, which contains: "
            f"{', '.join(sorted(entries))}. {fix}" + (f" {hint}" if hint else ""))

    def _compile_triton(self, input_tensors=None, out_specs=None,
                         params=None):
        """Compile the @triton.jit function; True when it recompiled."""
        if input_tensors is None and self._cubin is None:
            return False

        fn = self._triton_fn
        if input_tensors is not None and out_specs is not None:
            self._triton_signature = self._build_triton_signature(
                fn, input_tensors, out_specs, params)
        if self._triton_signature is None:
            raise RuntimeError(
                "Triton compilation requires input tensors for type inference")

        # the signature is in the hash: scalar types change the compiled layout
        h = hashlib.md5((inspect.getsource(fn.fn) + str(sorted(self._triton_constexprs.items()))
                         + str(sorted(self._triton_signature.items()))).encode()).hexdigest()
        if h == self._source_hash:
            return False

        _ensure_library_path_has_cuda_stubs()

        import triton
        from triton.compiler import ASTSource

        t0 = time.monotonic()
        compiled = triton.compile(ASTSource(fn=fn, signature=self._triton_signature,
                                            constexprs=self._triton_constexprs))
        self._compile_ms = (time.monotonic() - t0) * 1000
        self._cubin, self._is_cubin, self._detected_name = compiled.kernel, True, compiled.name
        self._built_math = None          # Triton's own compile
        self._source_hash = h
        self._triton_param_types = list(self._triton_signature.values())
        meta = compiled.metadata
        warp_size = getattr(meta, 'num_threads_per_warp', 32)
        self._triton_num_warps = meta.num_warps
        self._triton_shared = meta.shared
        self._triton_global_scratch_size = getattr(meta, 'global_scratch_size', 0)
        self._triton_profile_scratch_size = getattr(meta, 'profile_scratch_size', 0)
        triton_scratch_bytes = self._triton_global_scratch_size + self._triton_profile_scratch_size
        if triton_scratch_bytes > 0:
            self._kernel_scratch_mib = self._user_scratch_mib + ((triton_scratch_bytes + (1 << 20) - 1) >> 20)
            self._triton_scratch_offset = self._user_scratch_mib << 20
        self.default_block = meta.num_warps * warp_size
        self.default_smem = meta.shared

        _log(f"Compiled Triton kernel '{self._detected_name}': "
             f"{meta.num_warps} warps, {meta.shared}B smem, "
             f"{self._compile_ms:.0f}ms", _CYAN)
        return True
