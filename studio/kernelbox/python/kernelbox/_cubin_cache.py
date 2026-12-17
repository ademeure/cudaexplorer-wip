"""One persistent cubin-cache owner, with a version and lazy Dict handle.

A key names what compiled the cubin (:func:`compiler_identity`) besides the request (source,
arch, defines, math switches, debug), and nothing is cached while that identity is unknown. A
failure is kept only for a compile error NVRTC reported with a log, so a cache-ref reader can
report a racing precompile's failure; it never displaces a cubin and never answers a plain
lookup. Bound adapters keep their owner across reloads; transport failures are best-effort
misses with diagnostics."""
from __future__ import annotations

import json
import os
import sys
import time

_MISSING = object()

# The key's format. Keys older images wrote ("v4-<toolkit>") never match one, so their entries are
# simply missed, and they age out under the sweep's TTL.
_KEY_FORMAT = "v5"


def compiler_identity() -> str | None:
    """What compiles a cubin this cache keeps: in a Modal container, the image (MODAL_IMAGE_ID), which
    names every file the compile reads (the NVRTC library and its builtins, the CUDA and CCCL headers
    an include finds, cuda-python, KernelBox's own option list) and the environment the image sets.
    Every writer and every source lookup runs in the CPU NVRTC image, so they agree; a container of
    another image keys apart and compiles for itself. None elsewhere, where nothing names the headers
    and code a compile reads, so nothing is cached there. None too while an NVRTC that is not the
    image's pin may compile (KBOX_CUDA_STRICT=0, KBOX_NVRTC_ALLOW_MISMATCH=1), since the image alone
    would then name its cubins as the pin's."""
    from kerneltools.cuda_toolchain import strict_by_default
    image = (os.environ.get("MODAL_IMAGE_ID") or "").strip()
    if not image or not strict_by_default():
        return None
    return "img-" + "".join(c if (c.isalnum() or c in "-_.") else "_" for c in image)


class CubinCache:
    def __init__(self, version: str | None = None, factory=None, *, identity=compiler_identity):
        # a fixed version (tests), or None: the compiler identity names it on each use
        self.version = version
        self.factory = factory
        self.handle = None
        self._identity = identity

    def key_version(self) -> str | None:
        """The key's first field, or None when what compiles is unknown (nothing is cached)."""
        if self.version is not None:
            return self.version
        ident = self._identity() if self._identity is not None else None
        return None if ident is None else f"{_KEY_FORMAT}-{ident}"

    def cache_dict(self):
        """Acquire the named store on first use, never at module import."""
        if self.handle is None:
            if self.factory is None:
                import modal
                self.handle = modal.Dict.from_name(
                    "kbox-cubin-cache", create_if_missing=True)
            else:
                self.handle = self.factory()
        return self.handle

    def key(self, hashlib_mod, source: str, sm_arch: str, defines=None, *,
            math_flags=None) -> str | None:
        """The version/arch/debug/defines/source key, or None when what compiles is unknown;
        empty defines keep the legacy marker. A build with math switches (None: fast math, the
        product default) adds their hash, so IEEE and fast cubins never share a key; no switch
        keeps the key IEEE entries had before."""
        version = self.key_version()
        if version is None:
            return None
        from .nvrtc import _NVRTC_DEBUG, _math_opts
        flags = _math_opts(math_flags)
        math = (":m" + hashlib_mod.sha256(" ".join(flags).encode()).hexdigest()[:8]
                if flags else "")
        source_hash = hashlib_mod.sha256(source.encode("utf-8")).hexdigest()
        defines_hash = "00000000"
        if defines:
            canonical = json.dumps({str(k): v for k, v in defines.items()},
                                   sort_keys=True, default=str)
            defines_hash = hashlib_mod.sha256(canonical.encode("utf-8")).hexdigest()[:8]
        debug = "d1" if _NVRTC_DEBUG else "d0"
        return f"{version}:{sm_arch}:{debug}:{defines_hash}:{source_hash}{math}"

    def ref(self, hashlib_mod, source: str, sm_arch: str, defines=None,
            func_name=None, *, math_flags=None) -> dict:
        source_hash = hashlib_mod.sha256(source.encode("utf-8")).hexdigest()
        return {"kind": "kernelbox.cubin_cache_ref.v1",
                "cache_key": self.key(hashlib_mod, source, sm_arch, defines,
                                      math_flags=math_flags),
                "sm_arch": sm_arch, "source_sha256": source_hash,
                "source_sha16": source_hash[:16], "func_name": func_name}

    @staticmethod
    def _failure(operation, exc, suffix=""):
        print(f"[cubin_cache] {operation} failed ({type(exc).__name__}: "
              f"{exc}){suffix}", file=sys.stderr, flush=True)

    def _read(self, key, operation, suffix=""):
        try:
            key = key() if callable(key) else key
            if key is None:
                return _MISSING     # what compiles is unknown: nothing was kept under it
            cache = self.cache_dict()
            return cache.get(str(key))
        except KeyError:
            return _MISSING
        except Exception as exc:
            self._failure(operation, exc, suffix)
            return _MISSING

    def load_key(self, cache_key: str) -> dict | None:
        """References keep negative records and wrap legacy raw values."""
        value = self._read(cache_key, "key load")
        if value is _MISSING:
            return None
        return value if isinstance(value, dict) else {"cubin": value}

    def load(self, hashlib_mod, source: str, sm_arch: str, defines=None, *,
             math_flags=None) -> bytes | None:
        """Source lookup accepts both legacy bytes and timestamped records."""
        value = self._read(lambda: self.key(hashlib_mod, source, sm_arch, defines,
                                            math_flags=math_flags),
                           "load", " — falling through to NVRTC")
        cubin = value.get("cubin") if isinstance(value, dict) else value
        return cubin if isinstance(cubin, bytes) and len(cubin) <= 16 << 20 else None

    def store(self, hashlib_mod, source: str, sm_arch: str, cubin: bytes,
              defines=None, *, math_flags=None) -> None:
        try:
            key = self.key(hashlib_mod, source, sm_arch, defines, math_flags=math_flags)
            if key is not None:
                self.cache_dict().put(key, {"cubin": cubin, "ts": time.time()})
        except Exception as exc:
            self._failure("store", exc, " — cache miss downstream")

    def store_failure(self, hashlib_mod, source: str, sm_arch: str, *,
                      error_type: str, error: str, defines=None, func_name=None,
                      math_flags=None) -> dict | None:
        """Keep a compile error NVRTC reported with a log, so a cache-ref reader can report a racing
        precompile's failure without recompiling; callers pass no other failure. It never replaces
        a cubin already kept under the key. -> the ref, or None when what compiles is unknown."""
        ref = self.ref(hashlib_mod, source, sm_arch, defines, func_name,
                       math_flags=math_flags)
        if ref["cache_key"] is None:
            return None
        record = {"ok": False, "status": "compile_failed",
                  "error_type": str(error_type)[:128], "error": str(error)[-12000:],
                  "ts": time.time(), "source_sha16": ref["source_sha16"],
                  "sm_arch": sm_arch, "func_name": func_name}
        try:
            self.cache_dict().put(ref["cache_key"], record, skip_if_exists=True)
        except Exception as exc:
            self._failure("failure store", exc)
        return ref

    def load_racing(self, hashlib_mod, source: str, sm_arch: str, *, defines=None,
                    retry_on_miss: bool = False, retry_attempts: int = 10,
                    retry_interval_s: float = 0.02, retry_timeout_s=None,
                    retry_stats=None, math_flags=None):
        """Opt-in bounded waiting for a racing CPU precompile; normal misses are immediate."""
        cached = self.load(hashlib_mod, source, sm_arch, defines, math_flags=math_flags)
        if retry_stats is not None:
            retry_stats["lookup_count"] = int(retry_stats.get("lookup_count", 0)) + 1
        if cached is not None:
            if retry_stats is not None:
                retry_stats["initial_hits"] = int(retry_stats.get("initial_hits", 0)) + 1
            return cached
        if not retry_on_miss:
            return None
        retry_interval_s = max(0.0, min(1.0, float(retry_interval_s)))
        if retry_timeout_s is not None:
            try:
                retry_timeout_s = max(0.0, min(10.0, float(retry_timeout_s)))
            except (TypeError, ValueError):
                retry_timeout_s = None
        retry_attempts = max(0, min(100, int(retry_attempts))) \
            if retry_timeout_s is None else 1000000
        if retry_stats is not None:
            retry_stats["enabled"] = True
            retry_stats["max_attempts"] = retry_attempts
            retry_stats["interval_ms"] = int(round(retry_interval_s * 1000.0))
            if retry_timeout_s is not None:
                retry_stats["timeout_s"] = round(retry_timeout_s, 4)
        source_sha16 = hashlib_mod.sha256(source.encode("utf-8")).hexdigest()[:16]
        waited_s = 0.0
        deadline = time.monotonic() + retry_timeout_s if retry_timeout_s is not None else None
        for attempt in range(1, retry_attempts + 1):
            if deadline is not None and time.monotonic() >= deadline:
                break
            before_sleep = time.monotonic()
            if retry_interval_s:
                sleep_s = retry_interval_s
                if deadline is not None:
                    sleep_s = max(0.0, min(sleep_s, deadline - time.monotonic()))
                if sleep_s:
                    time.sleep(sleep_s)
            waited_s += time.monotonic() - before_sleep
            cached = self.load(hashlib_mod, source, sm_arch, defines,
                               math_flags=math_flags)
            if cached is None:
                continue
            if retry_stats is not None:
                retry_stats["retry_hits"] = int(retry_stats.get("retry_hits", 0)) + 1
                retry_stats["retry_attempts_total"] = int(
                    retry_stats.get("retry_attempts_total", 0)) + attempt
                retry_stats["retry_attempts_max"] = max(
                    int(retry_stats.get("retry_attempts_max", 0)), attempt)
                retry_stats["retry_wait_s"] = round(
                    float(retry_stats.get("retry_wait_s", 0.0)) + waited_s, 4)
            print(f"[cubin_cache] racing precompile hit after {attempt} "
                  f"retry tries source={source_sha16} sm_arch={sm_arch}",
                  file=sys.stderr, flush=True)
            return cached
        if retry_stats is not None:
            retry_stats["retry_misses"] = int(retry_stats.get("retry_misses", 0)) + 1
            retry_stats["retry_wait_s"] = round(
                float(retry_stats.get("retry_wait_s", 0.0)) + waited_s, 4)
        return None

    @staticmethod
    def _source_slots(source, defines):
        if isinstance(source, str):
            yield 0, source, defines
        elif isinstance(source, (list, tuple)):
            for i, value in enumerate(source):
                if isinstance(value, str):
                    per_defines = defines[i] if isinstance(defines, (list, tuple)) \
                        and i < len(defines) else defines
                    yield i, value, per_defines

    def resolve(self, hashlib_mod, kernel_source, sm_arch: str, defines=None, *,
                retry_on_miss=False, retry_attempts=10, retry_interval_s=0.02,
                retry_timeout_s=None, retry_stats=None, math_flags=None):
        """Return resolved sources, original positions needing compile, and hit count."""
        if sm_arch is None or kernel_source is None:
            return kernel_source, [], 0
        scalar = isinstance(kernel_source, str)
        if scalar:
            resolved = [kernel_source]
        elif isinstance(kernel_source, (list, tuple)):
            resolved = list(kernel_source)
        else:
            return kernel_source, [], 0
        fresh, hits = [], 0
        for i, source, per_defines in self._source_slots(kernel_source, defines):
            cached = self.load_racing(hashlib_mod, source, sm_arch,
                                      defines=per_defines, retry_on_miss=retry_on_miss,
                                      retry_attempts=retry_attempts,
                                      retry_interval_s=retry_interval_s,
                                      retry_timeout_s=retry_timeout_s,
                                      retry_stats=retry_stats, math_flags=math_flags)
            if cached is None:
                fresh.append(i)
            else:
                resolved[i] = cached
                hits += 1
        return resolved[0] if scalar else resolved, fresh, hits

    def populate(self, hashlib_mod, session, original_source, fresh_indices,
                 sm_arch: str, defines=None, *, math_flags=None):
        """Store freshly compiled session entries at their original source positions."""
        if sm_arch is None or not fresh_indices:
            return
        entries = getattr(session, "_entries", None)
        if not entries:
            return
        sources = [original_source] if isinstance(original_source, str) else original_source
        slots = {i: (source, per_defines)
                 for i, source, per_defines in self._source_slots(sources, defines)}
        for i in fresh_indices:
            if i not in slots or not -len(entries) <= i < len(entries):
                continue
            source, per_defines = slots[i]
            cubin = entries[i].get("cubin") if isinstance(entries[i], dict) else None
            if cubin:
                self.store(hashlib_mod, source, sm_arch, cubin, per_defines,
                           math_flags=math_flags)
