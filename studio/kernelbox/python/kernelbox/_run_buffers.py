"""run_cubin@1 buffers: payload limits, inputs, output seeds and their caches,
and numscope's copies of the outputs."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
import zlib

from typing import Any

from kerneltools import knobs
from rsi_core import run_cubin_schema as _schema, serve_mode
from .one_off_eval import _generate_input


_MAX_RUN_BATCH_ITEMS = _schema.MAX_RUN_BATCH_ITEMS


# An unknown key is refused: a payload naming a feature this evaluator lacks
# must fail, never run a plausible subset.
_RUN_PAYLOAD_KEYS = _schema.WORKER_PAYLOAD_KEYS


def _reject_unknown_payload_keys(payload) -> None:
    if not isinstance(payload, dict):
        return
    _schema.check_item_keys(
        payload,
        allowed=_RUN_PAYLOAD_KEYS,
        label="run_cubin@1 payload",
        error_message=lambda _lbl, unk: (
            f"run_cubin@1 payload has unknown keys {unk}: this evaluator "
            "refuses what it cannot honour (fail closed) — check the spelling "
            "and the deployed server's capabilities"),
    )


_MAX_RUN_PAYLOAD_BYTES = 48 * 1024 * 1024


_MAX_RUN_OUTPUTS = _schema.MAX_RUN_OUTPUTS


# zlib ratios reach ~1000:1, so cap during decompression, not after.
_MAX_DECODED_BLOB_BYTES = 256 * 1024 * 1024


_MAX_TOTAL_OUTPUT_BYTES = 8 * 1024 * 1024 * 1024


_MAX_TOTAL_OUTPUT_BYTES_ENV = "KBOX_ONE_OFF_MAX_OUTPUT_BYTES"


_SANITIZER_MIN_TIMEOUT_S = 30.0


# The driver writes the core before the failing call returns; an earlier
# watchdog would kill the worker mid-dump.
_COREDUMP_MIN_TIMEOUT_S = 15.0


def _max_total_output_bytes() -> int:
    """Read per item so a deploy can raise it without a rebuild; a bad value keeps the default."""
    return knobs.env_int(_MAX_TOTAL_OUTPUT_BYTES_ENV,
                        _MAX_TOTAL_OUTPUT_BYTES,
                        low=1024 * 1024, high=1024 ** 4)


def _decode_blob(spec: dict, *, label: str) -> bytes:
    data_b64 = spec.get("data_b64")
    if not isinstance(data_b64, str) or not data_b64:
        raise ValueError(f"{label}: requires a non-empty base64 'data_b64'")
    try:
        raw = base64.b64decode(data_b64, validate=True)
    except Exception as exc:
        raise ValueError(f"{label}: invalid base64: {exc}") from exc
    encoding = spec.get("encoding", "b64")
    if encoding == "zlib+b64":
        try:
            d = zlib.decompressobj()
            raw = d.decompress(raw, _MAX_DECODED_BLOB_BYTES + 1)
        except zlib.error as exc:
            raise ValueError(f"{label}: zlib decompress failed: {exc}") from exc
        if len(raw) > _MAX_DECODED_BLOB_BYTES or d.unconsumed_tail:
            raise ValueError(
                f"{label}: decompresses past the {_MAX_DECODED_BLOB_BYTES}-"
                "byte blob cap")
    elif encoding != "b64":
        raise ValueError(
            f"{label}: unsupported encoding {encoding!r} "
            "(expected 'b64' or 'zlib+b64')")
    if len(raw) > _MAX_DECODED_BLOB_BYTES:
        raise ValueError(
            f"{label}: {len(raw)} bytes exceeds the "
            f"{_MAX_DECODED_BLOB_BYTES}-byte blob cap")
    return raw


# A digest reads a tensor to host this many bytes at a time (_device_sha256), so the host holds one
# slice, never the buffer: an item's inputs or outputs may hold 8 GiB (KBOX_ONE_OFF_MAX_OUTPUT_BYTES),
# and on a local GPU the item runs inside the KernelBox server.
_DIGEST_SLICE_BYTES = 64 * 1024 * 1024


def _device_sha256(t, slice_bytes: "int | None" = None) -> str:
    """The sha256 of tensor ``t``'s bytes in the order ``t.reshape(-1).contiguous()`` lays them out,
    the digest of the whole buffer, read to host one slice of ``slice_bytes`` (default
    _DIGEST_SLICE_BYTES) at a time, so the host holds one slice at once wherever ``t`` lives."""
    import torch
    data = t.detach().reshape(-1).contiguous().view(torch.uint8)
    step = max(1, int(slice_bytes or _DIGEST_SLICE_BYTES))
    digest = hashlib.sha256()
    for start in range(0, data.numel(), step):
        digest.update(data[start:start + step].cpu().numpy())
    return digest.hexdigest()


# about 0.15 s of sha256 per item
_INPUT_SHA256_MAX_MIB = 256


_INPUT_SHA256_MAX_ENV = "KBOX_INPUT_SHA256_MAX_MIB"


def _input_sha256_max_bytes() -> int:
    return knobs.env_int(_INPUT_SHA256_MAX_ENV, _INPUT_SHA256_MAX_MIB,
                        low=0, high=1 << 20) << 20


def _input_sha256(torch, inputs, timings: dict | None = None, *,
                  max_bytes: int | None = None) -> list:
    """sha256 per input of the bytes the kernel gets, hashed a slice at a time.
    None for an input over ``max_bytes`` or one that cannot be read back."""
    t0 = time.monotonic()
    out: list = []
    for t in inputs:
        try:
            if max_bytes is not None and t.numel() * t.element_size() > max_bytes:
                out.append(None)
                continue
            out.append(_device_sha256(t))
        except Exception:                                # noqa: BLE001 — advisory
            out.append(None)
    if timings is not None:
        timings["input_sha256_s"] = round(time.monotonic() - t0, 4)
    return out


def _input_digest_fields(torch, inputs, timings: dict | None = None) -> dict:
    cap = _input_sha256_max_bytes()
    digests = _input_sha256(torch, inputs, timings, max_bytes=cap)
    out: dict = {"input_sha256": digests}
    skipped = [i for i, d in enumerate(digests) if d is None]
    if skipped:
        names = ", ".join(f"inputs[{i}]" for i in skipped)
        out["input_sha256_note"] = (
            f"{names} not hashed (null): an input over this server's "
            f"{cap >> 20} MiB cap ({_INPUT_SHA256_MAX_ENV}), or one whose "
            "bytes could not be read back. A null proves nothing about "
            "the bytes; compare those inputs by their request.")
    return out


def _materialize_input(torch, spec: dict, *, index: int, seed: int,
                       applied: "list | None" = None):
    """Raw specs decode here; every other distribution goes through
    one_off_eval's generator so the contracts cannot drift."""
    if str(spec.get("distribution", "randn")).lower() == "raw":
        raw = _decode_blob(spec, label=f"inputs[{index}]")
        plain = dict(spec)
        plain["data_b64"] = base64.b64encode(raw).decode()
        plain["encoding"] = "b64"
        return _generate_input(torch, plain, {}, seed=seed, index=index,
                               applied=applied)
    # the tensor a transform replaces holds the input's values too
    return _generate_input(torch, dict(spec), {}, seed=seed, index=index,
                           applied=applied, dropped=lambda t: zero_inputs(torch, [t]))


#: input tensors whose zeroing failed, kept for the life of the process so that torch never hands
#: their blocks to another run or back to the driver (arenas leak the same way, ``_zero_before_free``)
_UNZEROED_INPUTS: list = []


def zero_cuda_tensors(torch, tensors, *, sync: bool = True, timer=None,
                      error_prefix: str = "tensor zeroing: could not zero CUDA tensors before release") -> "str | None":
    """Zero CUDA tensors owned by torch's caching allocator before dropping references so blocks
    returning to the pool or driver hold only zeros. Never call on shared VMM arena views.
    ``timer`` is the caller's ``_timed(timings, "<phase>_s")`` for the zeroing, named there with a
    literal phase so the residual accounting can classify it."""
    cuda = [t for t in tensors if t is not None and getattr(t, "is_cuda", False)]
    if not cuda:
        return None
    tmod = torch if torch is not None else sys.modules.get("torch")
    try:
        with timer if timer is not None else contextlib.nullcontext():
            for t in cuda:
                t.zero_()
            if sync and tmod is not None and hasattr(getattr(tmod, "cuda", None), "synchronize"):
                for device in {t.device for t in cuda}:
                    tmod.cuda.synchronize(device)
    except Exception as exc:                             # noqa: BLE001
        _UNZEROED_INPUTS.extend(cuda)
        return (f"{error_prefix}, so their memory is kept and never reused "
                f"({type(exc).__name__}: {exc})")
    return None


def zero_inputs(torch, inputs, timings: "dict | None" = None) -> "str | None":
    """Zero a finished item's CUDA input tensors, so that the blocks torch's caching allocator
    gets back, and the device memory it later returns to the driver, hold nothing of the run
   . The arena zeroing cannot reach them: they are this process's own allocations, and
    on a warm or local backend this process serves the next person too. -> None, or why the
    zeroing failed; the tensors are then kept and never freed."""
    cuda = [t for t in inputs if getattr(t, "is_cuda", False)]
    if not cuda:
        return None
    from ._session_bench import _timed
    return zero_cuda_tensors(
        torch, cuda, sync=True, timer=_timed(timings, "input_zero_s"),
        error_prefix="input zeroing: the run's input tensors could not be zeroed",
    )


def _seed_tensor_like(torch, view, raw: bytes, *, label: str, profile=None):
    from ._session_bench import _timed
    nbytes = view.numel() * view.element_size()
    if len(raw) != nbytes:
        raise ValueError(
            f"{label}: seed decodes to {len(raw)} bytes, buffer needs "
            f"exactly {nbytes}")
    with _timed(profile, "host_stage_s"):
        flat = _host_tensor_over(torch, raw)
    with _timed(profile, "to_device_call_s"):
        return flat.to(view.device).view(view.dtype).reshape(view.shape)


def _host_tensor_over(torch, raw: bytes):
    """No copy: the bytes are only read. ``bytearray(raw)`` cost 87 ms per
    377 MB, more than the H2D copy, on every launch of a ktime batch."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(raw, dtype=torch.uint8)


def _copy_bytes(torch, dst, src):
    """``dst.copy_(src)`` byte for byte: a bool copy on the CPU turns every byte other than 0 into 1,
    so the kernel would see other bytes than the seed's digest names."""
    if dst.dtype == torch.bool:
        dst, src = dst.view(torch.uint8), src.view(torch.uint8)
    dst.copy_(src)


def _clone_bytes(torch, t):
    """``t.detach().clone()`` byte for byte, as :func:`_copy_bytes` copies."""
    if t.dtype == torch.bool:
        return t.detach().view(torch.uint8).clone().view(torch.bool)
    return t.detach().clone()


def _apply_output_seeds(torch, views, seeds, *, profile, seed_resolver=None):
    from ._session_bench import _timed
    from ._output_buffers import TORCH_DTYPE_TO_TYPESTR
    from ._seed_device import apply_fast_seed, apply_mix_seed, generator_fixed
    # One check for every buffer: while the generator differs from the one this process loaded, no
    # device route and no cache of the resolver serves a recipe, and each takes the general path
    # (_seed_device.generator_fixed).
    fixed = generator_fixed()
    if not fixed:
        seed_resolver = None
    seeds = list(seeds)
    echoes = [{"source": "none"} for _ in views]
    for i, spec in seeds:
        if not isinstance(spec, dict):
            raise ValueError(f"outputs[{i}].seed must be a dict")
        # The ordinary fill's digest and caches describe the ordinary bytes. The sparse
        # edits happen below on every path, including device tiles and cache hits.
        spec = {k: v for k, v in spec.items() if k != "nonfinite"}
        view = views[i]
        if view.dtype not in TORCH_DTYPE_TO_TYPESTR:
            raise ValueError(
                f"outputs[{i}]: dtype {view.dtype} has no "
                "zero-copy VMM view — seeded in/out buffers "
                "would be silently lost; use a widened dtype "
                "(e.g. float32) for seeded outputs")
        part = {"output_index": i, "nbytes": view.numel() * view.element_size(),
                "device": str(view.device)}
        profile["buffers"].append(part)
        echo = apply_fast_seed(torch, view, spec,
                               label=f"outputs[{i}].seed", profile=part, fixed=fixed)
        if echo is not None:
            echoes[i] = echo
            continue
        # device cache hit: a copy, never an alias
        dcache = getattr(seed_resolver, "device", None)
        dkey = dcache.key(spec, view) if dcache is not None else None
        hit = dcache.get(dkey) if dkey is not None else None
        if hit is not None:
            cached, echoes[i] = hit
            with _timed(part, "write_call_s"):
                _copy_bytes(torch, view, cached)
            part["path"] = "device_cache"
            continue
        # A mix fill is regenerated each Run with its digest hashed once per recipe, unless the
        # resolver holds its bytes or will (a byte cache hit costs less than regenerating them).
        keeps = getattr(seed_resolver, "keeps", None)
        if keeps is None or not keeps(spec, part["nbytes"]):
            echo = apply_mix_seed(torch, view, spec, label=f"outputs[{i}].seed", profile=part,
                                  fixed=fixed)
            if echo is not None:
                echoes[i] = echo
                if dkey is not None:
                    dcache.put(torch, dkey, view, echo)
                continue
        with _timed(part, "resolve_s"):
            if spec.get("artifact") is not None:
                # An output's seed is the one field whose artifact the router points at its
                # caller's own staging directory (mcp/ephemeral_stores.py), so it is the one place
                # a worker reads one; _seed_raw_bytes refuses it everywhere else.
                from ._artifact_seed import artifact_bytes
                raw, echoes[i] = artifact_bytes(spec, nbytes=part["nbytes"],
                                                label=f"outputs[{i}].seed")
            else:
                raw, echoes[i] = (seed_resolver or _seed_raw_bytes)(
                    spec, nbytes=part["nbytes"], label=f"outputs[{i}].seed")
        if raw is None:
            with _timed(part, "write_call_s"):
                view.zero_()
        else:
            if len(raw) != part["nbytes"]:
                raise ValueError(f"outputs[{i}].seed: seed decodes to {len(raw)} "
                                 f"bytes, buffer needs exactly {part['nbytes']}")
            with _timed(part, "host_stage_s"):
                tensor = _host_tensor_over(torch, raw)
                tensor = tensor.view(view.dtype).reshape(view.shape)
            with _timed(part, "write_call_s"):
                _copy_bytes(torch, view, tensor)
            del tensor
            if dkey is not None:
                # taken before any launch writes the buffer
                dcache.put(torch, dkey, view, echoes[i])
    from ._seed_nonfinite import apply
    for i, spec in seeds:
        if "nonfinite" in spec:
            echoes[i] = dict(echoes[i], nonfinite=apply(torch, views[i], spec["nonfinite"]))
    return echoes


# The output seed fills measured on the GPU before the first launch (_page_side_run, _sm_side_run).
_MEASURED_FILLS = ("page_side", "side_hash", "sm_side", "sm_supplemental")


def _seed_raw_bytes(seed_spec: Any, *, nbytes: int, label: str
                    ) -> tuple[bytes | None, dict]:
    """(raw bytes, or None for zeros; echo entry). Never touches a GPU."""
    if not isinstance(seed_spec, dict):
        raise ValueError(f"{label} must be a dict")
    if seed_spec.get("artifact") is not None:
        # an output's seed reads its artifact before it gets here (_apply_output_seeds)
        from ._artifact_seed import refuse_elsewhere
        refuse_elsewhere(label)
    if seed_spec.get("fill") == "zeros":
        return None, {"source": "zeros"}
    if seed_spec.get("fill") in _MEASURED_FILLS:
        from ._page_side_run import resolved_bytes
        return resolved_bytes(seed_spec, nbytes=nbytes, label=label)
    if seed_spec.get("pattern") is not None:
        from kerneltools import seed_patterns
        return seed_patterns.expand(seed_spec, nbytes=nbytes, label=label,
                                    echo=True)
    if seed_spec.get("file") is not None:
        from .one_off_eval import _resolve_file_input_path
        resolved = _resolve_file_input_path(seed_spec.get("file"),
                                            label=label, field="file")
        size = os.path.getsize(resolved)
        if size > nbytes:
            raise ValueError(f"{label}: staged file is {size} bytes, the "
                             f"buffer holds {nbytes}")
        if size > _MAX_DECODED_BLOB_BYTES:
            raise ValueError(f"{label}: staged file exceeds the "
                             f"{_MAX_DECODED_BLOB_BYTES}-byte blob cap")
        with open(resolved, "rb") as fh:
            raw = fh.read()
        if len(raw) != size:
            raise ValueError(f"{label}: staged file changed while reading")
        sha = hashlib.sha256(raw).hexdigest()
        want = seed_spec.get("sha256")
        if want is not None and (not isinstance(want, str)
                                 or want.lower() != sha):
            from .staging_owner import public_path
            raise ValueError(
                f"{label}: staged file {public_path(seed_spec.get('file'))!r} has sha256 "
                f"{sha[:16]}…, the caller expected {str(want)[:16]}… — "
                "stale or overwritten staging; re-stage it")
        if len(raw) < nbytes:
            raw = raw + b"\0" * (nbytes - len(raw))
        return raw, {"source": "file", "sha256": sha, "bytes": size}
    raw = _decode_blob(seed_spec, label=label)
    return raw, {"source": "inline"}


# Pattern-seed bytes are a pure function of recipe and size, so a rerun skips
# the numpy expansion (0.66 s for 600 MB of seeds).
_SEED_CACHE_BYTES_ENV = "KBOX_SEED_CACHE_BYTES"


_SEED_CACHE_BYTES_DEFAULT = 1 << 30


class _SeedBytesCache:
    """Process-wide LRU of digest-verified pattern-seed bytes, bounded by bytes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict = {}         # key -> (raw, echo); insertion = LRU order
        self._bytes = 0

    @staticmethod
    def limit() -> int:
        raw = os.environ.get(_SEED_CACHE_BYTES_ENV, "")
        if not raw:
            return _SEED_CACHE_BYTES_DEFAULT
        try:
            return max(0, int(raw))
        except ValueError:
            return _SEED_CACHE_BYTES_DEFAULT

    def get(self, key):
        with self._lock:
            hit = self._entries.pop(key, None)
            if hit is None:
                return None
            self._entries[key] = hit            # most recently used last
            return hit

    def put(self, key, raw: bytes, echo: dict) -> None:
        cap = self.limit()
        if not isinstance(raw, bytes) or len(raw) > cap:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._bytes -= len(old[0])
            while self._entries and self._bytes + len(raw) > cap:
                oldest = next(iter(self._entries))
                victim, _e = self._entries.pop(oldest)
                self._bytes -= len(victim)
            self._entries[key] = (raw, dict(echo))
            self._bytes += len(raw)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    def stats(self) -> dict:
        with self._lock:
            return {"entries": len(self._entries), "bytes": self._bytes,
                    "limit": self.limit()}


_SEED_CACHE = _SeedBytesCache()


_SEED_DEVICE_CACHE_BYTES_ENV = "KBOX_SEED_DEVICE_CACHE_BYTES"


_SEED_DEVICE_CACHE_BYTES_DEFAULT = 4 << 30


_SEED_DEVICE_CACHE_FREE_SHARE = 0.25


# a smaller seed re-expands in well under a second
_SEED_DEVICE_CACHE_MIN_BYTES = 1 << 20


# Payload keys under which one item writes its seeds more than once.
_RESEEDING_KEYS = ("benchmark", "repeat", "l2_start")


def _recipe_key(spec):
    """The JSON text that keys a recipe (without its nonfinite edits) in every seed cache, or None
    when no cache may key it: it is not JSON, or it holds a NaN, since JSON spells every NaN payload
    and sign alike, so two recipes with other bytes would share one entry (fills2 round 3)."""
    try:
        return json.dumps({k: v for k, v in spec.items() if k != "nonfinite"}, sort_keys=True,
                          allow_nan=False)
    except (TypeError, ValueError):
        return None


class _DeviceSeedCache:
    """Device copies of freshly seeded output buffers, for one dispatch.

    A later write of the same pattern or verified staged blob into a buffer of the same dtype,
    shape and device is a device-to-device copy (never an alias) instead of a
    CPU re-expansion (7.7 s per 512 MB randn). Only recipes the dispatch writes
    twice and buffers of ``_SEED_DEVICE_CACHE_MIN_BYTES`` or more qualify; an
    out-of-memory copy keeps nothing."""

    def __init__(self, eligible=()) -> None:
        import threading
        self.eligible = set(eligible)
        self._entries: dict = {}        # key -> (tensor, echo); order = LRU
        # a timed-out call's thread may still run while the dispatch ends
        self._lock = threading.RLock()
        self._closed = False
        self._bytes = 0
        self._cuda = None               # torch, once a CUDA copy was kept
        self.hits = 0

    @staticmethod
    def recipe(spec):
        """Key the complete recipe including the owner for a staged file.

        The router gives a staged blob one immutable, content-addressed name in
        its owner's directory. The first write still reads it and checks the
        requested digest before put(). Reuse that snapshot for this dispatch
        only. Leave arbitrary files, shared paths and manifest seeds uncached.
        """
        if isinstance(spec, dict) and "file" in spec:
            from .staging_owner import OWNED_BLOB_RE
            path, sha = spec["file"], spec.get("sha256")
            if (isinstance(path, str) and isinstance(sha, str)
                    and not spec.keys() - {"file", "sha256", "nonfinite"}
                    and OWNED_BLOB_RE.fullmatch(path)
                    and path.endswith("/blob-" + sha.lower() + ".bin")):
                return _recipe_key(dict(spec, sha256=sha.lower()))
            return None
        if (isinstance(spec, dict) and spec.get("pattern") not in (None, "zero")
                and spec.get("fill") not in ("zeros", *_MEASURED_FILLS)):
            return _recipe_key(spec)
        return None

    @staticmethod
    def limit() -> int:
        return knobs.env_int(_SEED_DEVICE_CACHE_BYTES_ENV,
                            _SEED_DEVICE_CACHE_BYTES_DEFAULT,
                            low=0, high=1 << 50)

    def key(self, spec, view):
        recipe = self.recipe(spec)
        if recipe is None or recipe not in self.eligible:
            return None
        if view.numel() * view.element_size() < _SEED_DEVICE_CACHE_MIN_BYTES:
            return None
        return (recipe, str(view.dtype), tuple(view.shape), str(view.device))

    def get(self, key):
        with self._lock:
            hit = self._entries.pop(key, None)
            if hit is None:
                return None
            self._entries[key] = hit            # most recently used last
            self.hits += 1
            return hit[0], dict(hit[1])

    @staticmethod
    def _clone(torch, view):
        return _clone_bytes(torch, view)

    @staticmethod
    def _free_bytes(torch, view):
        """None off CUDA; 0 when unreadable (then nothing is kept)."""
        if view.device.type != "cuda":
            return None
        try:
            return int(torch.cuda.mem_get_info(view.device)[0])
        except Exception:  # noqa: BLE001 — unknown: keep nothing
            return 0

    @staticmethod
    def _is_oom(torch, exc) -> bool:
        oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if isinstance(oom, type) and isinstance(exc, oom):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _evict_one(self) -> None:
        self._forget(next(iter(self._entries)))

    def _forget(self, key) -> None:
        # no local may keep the tensor, or empty_cache() leaves its block in torch's pool;
        # zero before dropping so reused/freed blocks hold no seed bytes
        tensor = self._entries.pop(key)[0]
        self._bytes -= tensor.numel() * tensor.element_size()
        zero_cuda_tensors(self._cuda, [tensor], sync=True)
        del tensor

    def put(self, torch, key, view, echo) -> None:
        with self._lock:
            if not self._closed:
                self._put(torch, key, view, echo)

    def _put(self, torch, key, view, echo) -> None:
        nbytes = view.numel() * view.element_size()
        cap = self.limit()
        free = self._free_bytes(torch, view)
        if free is not None:
            cap = min(cap, int((free + self._bytes) * _SEED_DEVICE_CACHE_FREE_SHARE))
        if nbytes > cap or key in self._entries:
            return
        evicted = False
        while self._entries and self._bytes + nbytes > cap:
            self._evict_one()
            evicted = True
        if evicted:
            self._empty_cache()
        try:
            copy = self._clone(torch, view)
        except Exception as exc:
            if not self._is_oom(torch, exc):
                raise
            self._empty_cache()
            return
        self._entries[key] = (copy, dict(echo))
        self._bytes += nbytes
        if copy.device.type == "cuda":
            self._cuda = torch

    def drop(self, recipe) -> None:
        with self._lock:
            self._drop_keys([k for k in self._entries if k[0] == recipe])

    def drop_staged(self) -> bool:
        """Return whether we dropped staged copies. Keep them out for the rest of the dispatch."""
        with self._lock:
            gone = [k for k, (_, echo) in self._entries.items() if echo.get("source") == "file"]
            self.eligible.difference_update(k[0] for k in gone)
            self._drop_keys(gone)
            return bool(gone)

    def _drop_keys(self, gone) -> None:
        for k in gone:
            self._forget(k)
        if gone:
            self._empty_cache()

    def _empty_cache(self) -> None:
        # the worker allocates its own buffers: freed memory must go back to the driver
        if self._cuda is not None:
            try:
                self._cuda.cuda.empty_cache()
            except Exception:  # noqa: BLE001 — best effort
                pass

    def clear(self, *, close=False) -> None:
        with self._lock:
            if close:  # A temporary GPU handoff clears the cache but keeps the dispatch open.
                self._closed = True
            tensors = [entry[0] for entry in self._entries.values()]
            self._entries.clear()
            self._bytes = 0
            zero_cuda_tensors(self._cuda, tensors, sync=True)
            del tensors
            self._empty_cache()
            self._cuda = None

    def stats(self) -> dict:
        return {"entries": len(self._entries), "bytes": self._bytes,
                "limit": self.limit(), "hits": self.hits}


class _BatchSeedMemo:
    """Validated seed bytes for repeated recipes in one call, plus the
    dispatch's device copies (``device``). A chunked background batch shares
    one memo across its calls."""
    def __init__(self, payloads):
        counts = {}
        writes = {}
        self.remaining = {}
        for payload in payloads:
            if isinstance(payload, (str, bytes)):
                if len(payload) > _MAX_RUN_PAYLOAD_BYTES:
                    continue
            elif not isinstance(payload, dict):
                continue
            try:
                item = (json.loads(payload) if isinstance(payload, (str, bytes))
                        else payload)
                again = 2 if any(item.get(k) is not None
                                 for k in _RESEEDING_KEYS) else 1
                for output in item.get("outputs", []):
                    seed = _keyed_seed(output)
                    key = self._key(seed)
                    if key is not None:
                        counts[key] = counts.get(key, 0) + 1
                    recipe = _DeviceSeedCache.recipe(seed)
                    if recipe is not None:
                        writes[recipe] = writes.get(recipe, 0) + again
                for recipe in self._recipes(item):
                    self.remaining[recipe] = self.remaining.get(recipe, 0) + 1
            except (ValueError, TypeError, AttributeError):
                pass  # the original item owner reports malformed payloads in order
        self.repeated = {key for key, count in counts.items() if count > 1}
        self.device = _DeviceSeedCache(r for r, n in writes.items() if n > 1)
        self.entries = {}
        self.bytes = 0
        self.limit = min(_max_total_output_bytes(), _MAX_TOTAL_OUTPUT_BYTES)
        # time spent between item windows; lookups run inside an item's seed_s
        self.outside_s = 0.0

    @staticmethod
    def _recipes(item) -> set:
        """The key text of every recipe ``item`` names, as the device copies key it and as the CPU
        bytes key it (:func:`_recipe_key`, one text where both key a recipe). The CPU bytes of a
        zero fill, which the device copies leave out, were counted in the device's terms alone, so
        a zero recipe repeated across a chunked batch's calls was dropped after each call and
        expanded in each (fills2 round 3)."""
        out = set()
        if not isinstance(item, dict):
            return out
        try:
            for output in item.get("outputs", []) or []:
                seed = _keyed_seed(output)
                out.update(k for k in (_DeviceSeedCache.recipe(seed), _BatchSeedMemo._key(seed))
                           if k is not None)
        except (TypeError, AttributeError):
            pass
        return out

    def item_finished(self, item) -> None:
        """An item ended: drop device copies no unfinished item names, so a
        later item's arena gets that memory."""
        t0 = time.monotonic()
        try:
            for recipe in self._recipes(item):
                left = self.remaining.get(recipe, 0) - 1
                self.remaining[recipe] = left
                if left <= 0:
                    self.device.drop(recipe)
        finally:
            self.outside_s += time.monotonic() - t0

    def release_call(self) -> None:
        """One call of a longer dispatch ended. Device copies stay for the next call, and so do the
        CPU bytes of a recipe an unfinished item still names: ``repeated`` counts the whole
        dispatch, so a recipe repeated only across a chunked batch's calls was expanded and hashed
        in full in each (fills2 round 2)."""
        t0 = time.monotonic()
        try:
            self._drop_cpu_entries(keep_named=True)
        finally:
            self.outside_s += time.monotonic() - t0

    def _drop_cpu_entries(self, *, keep_named=False) -> None:
        """Drop the CPU bytes in place; with ``keep_named``, all but a recipe an unfinished item
        names."""
        if not keep_named:
            self.entries.clear()
            self.bytes = 0
            return
        for key in [k for k in self.entries if self.remaining.get(k[0], 0) <= 0]:
            raw, _echo = self.entries.pop(key)
            self.bytes -= len(raw)

    def release(self) -> None:
        """The dispatch ended. Timed here, not via release_call, so the CPU
        cleanup is not counted twice."""
        t0 = time.monotonic()
        try:
            self._drop_cpu_entries()
            self.device.clear(close=True)
        finally:
            self.outside_s += time.monotonic() - t0

    @staticmethod
    def _key(spec):
        """The key of a pattern recipe with a digest in the batch memo and the process cache
        (:func:`_recipe_key`), else None."""
        if isinstance(spec, dict) and spec.get("pattern") is not None and (
                isinstance(spec.get("sha256"), str)
                or isinstance(spec.get("digest"), str)):
            return _recipe_key(spec)
        return None

    def keeps(self, spec, nbytes) -> bool:
        """Does this resolver hold ``spec``'s bytes, or keep them once built: a recipe with a
        digest that it already holds, that this call repeats and that still fits beside what the
        call holds (as :meth:`__call__` decides), or that the process cache keeps (at most its
        limit, for a request that keeps something)?"""
        recipe = self._key(spec)
        if recipe is None:
            return False
        return ((recipe, nbytes) in self.entries
                or (recipe in self.repeated and self.bytes + nbytes <= self.limit)
                or (nbytes <= _SEED_CACHE.limit() and not serve_mode.keep_nothing()))

    def __call__(self, spec, *, nbytes, label):
        recipe = self._key(spec)
        key = (recipe, nbytes)
        if key in self.entries:
            raw, echo = self.entries[key]
            return raw, dict(echo)
        hit = _SEED_CACHE.get(key) if recipe is not None else None
        if hit is not None:
            raw, echo = hit
            echo = dict(echo)
        else:
            raw, echo = _seed_raw_bytes(spec, nbytes=nbytes, label=label)
            # a request that keeps nothing leaves no seed bytes in the process-wide cache
            if recipe is not None and isinstance(raw, bytes) and not serve_mode.keep_nothing():
                _SEED_CACHE.put(key, raw, echo)
        if recipe in self.repeated and isinstance(raw, bytes) and self.bytes + len(raw) <= self.limit:
            self.entries[key] = (raw, dict(echo))
            self.bytes += len(raw)
        return raw, echo


def _seed_identity(echo) -> tuple:
    from rsi_core.digest import echo_digest
    src = echo.get("source") if isinstance(echo, dict) else None
    nf = echo.get("nonfinite") if isinstance(echo, dict) else None
    return (src, echo_digest(echo), json.dumps(nf, sort_keys=True) if nf is not None else None)


def _keyed_seed(output):
    """The seed as keyed at seed time: a pattern recipe with no ``elem``
    takes the spec's. Never raises."""
    seed = output.get("seed") if isinstance(output, dict) else None
    if (isinstance(seed, dict) and seed.get("elem") is None
            and "seed" in _pattern_recipe_keys(output)):
        elem = _spec_elem(output.get("spec"))
        if elem is not None:
            return dict(seed, elem=elem)
    return seed


def _pattern_recipe_keys(o: dict) -> list[str]:
    keys = []
    seed = o.get("seed")
    # the forms _seed_raw_bytes reads before a pattern win over it
    if isinstance(seed, dict) and seed.get("pattern") is not None \
            and seed.get("fill") not in ("zeros", *_MEASURED_FILLS):
        keys.append("seed")
    exp = o.get("expected")
    if isinstance(exp, dict) and exp.get("pattern") is not None:
        keys.append("expected")             # _expected_bytes reads it first
    return keys


def _spec_elem(spec) -> str | None:
    """Short recipe elem of a spec's dtype ("float32;n=16" -> "f32"), or None.
    Torch-free and NumPy-free: the router calls it at submit time on its event loop, for every
    output's size, so it reads run_echoes' tables, which name the same elems as seed_patterns'
   ."""
    from kerneltools.run_echoes import ELEM_BYTES, LONG_ELEM_SPELLINGS
    name = spec.split(";")[0].strip() if isinstance(spec, str) else ""
    if name in ELEM_BYTES:
        return name
    return LONG_ELEM_SPELLINGS.get(name)


def _recipe_elem(o: dict, key: str, *, label: str) -> str:
    """Output ``o``'s recipe elem: its own, else the spec's dtype; refused when
    neither gives one. A named elem wins over the spec: that is how a buffer
    declared as another dtype (bfloat16 as int16) gets seeded. Reads run_echoes'
    NumPy-free tables so submit validation stays off NumPy."""
    from kerneltools import run_echoes
    spec = o.get("spec")
    given = o[key].get("elem")
    from_spec = _spec_elem(spec)
    if given is None:
        if from_spec is not None:
            return from_spec
        name = spec.split(";")[0].strip() if isinstance(spec, str) else ""
        why = ("names no dtype (it takes the first input's when the plan "
               "runs, which a recipe cannot know)" if not name
               else "gives none a recipe can store")
        msg = (f"{label}.{key}: the pattern recipe names no 'elem' and the "
               f"output spec {spec!r} {why}; name "
               f"'elem' (one of {sorted(run_echoes.ELEM_BYTES)})")
        if isinstance(spec, str) and spec.split(";")[0].strip() == "bool":
            msg += ("; a bool output stores one byte per element, so write "
                    "'elem': 'u8' with values 0 and 1")
        raise ValueError(msg)
    return run_echoes.check_elem(given, label=f"{label}.{key}")


def _check_output_recipes(o: dict, *, label: str) -> dict:
    """Request-only seed/expected checks, run before the plan so a bad one
    does not cost the run. Returns a copy of ``o`` with each recipe's elem
    filled in."""
    exp = o.get("expected")
    if exp is not None and not isinstance(exp, dict):
        raise ValueError(
            f"{label}.expected must be a dict: {{data_b64, encoding?}}, "
            "{file: 'staging/<name>', sha256?} or {pattern, elem?, ...}, "
            "each with atol? and rtol?")
    seed = o.get("seed")
    if isinstance(seed, dict) and seed.get("artifact") is not None:
        from ._artifact_seed import check_seed
        o = dict(o, seed=check_seed(seed, elem=_spec_elem(o.get("spec")),
                                    label=f"{label}.seed"))
    if isinstance(exp, dict) and exp.get("artifact") is not None:
        from ._artifact_seed import refuse_elsewhere
        refuse_elsewhere(f"{label}.expected")
    # only on the form the worker reads: a fill or a pattern comes first
    from .one_off_eval import check_staged_path
    for key in ("seed", "expected"):
        spec = o.get(key)
        if isinstance(spec, dict) and spec.get("file") is not None \
                and spec.get("pattern") is None \
                and spec.get("fill") not in ("zeros", *_MEASURED_FILLS):
            check_staged_path(spec["file"], label=f"{label}.{key}",
                              field="file")
    for key in _pattern_recipe_keys(o):
        elem = _recipe_elem(o, key, label=label)
        if o[key].get("elem") is None:
            o = dict(o, **{key: dict(o[key], elem=elem)})
    return o


def short_elem_outputs(outputs: list) -> list:
    """``outputs`` with each recipe's ``elem`` in its short spelling, so a
    worker deployed before the long spellings still reads it."""
    out = []
    for o in outputs:
        if isinstance(o, dict):
            for key in _pattern_recipe_keys(o):
                short = _recipe_elem(o, key, label="outputs")
                if o[key].get("elem") != short:
                    o = dict(o, **{key: dict(o[key], elem=short)})
        out.append(o)
    return out


def _numscope_analyze_output(ns, torch, index: int, actual,
                             expected_raw: bytes, ok: bool) -> None:
    """Feed one compared output to numscope. Expected is rebuilt here rather
    than threaded out of _compare_output so the verdict path stays untouched;
    every failure lands in the report, never the verdict."""
    if not ns:
        return
    try:
        expected = _seed_tensor_like(torch, actual, expected_raw,
                                     label=f"outputs[{index}].expected")
    except Exception as exc:      # noqa: BLE001 — advisory layer
        ns.note_error(f"outputs[{index}]", exc)
        return
    try:
        ns.analyze(f"outputs[{index}]", actual, expected, ok)
    finally:
        zero_cuda_tensors(torch, [expected], sync=True)


def _numscope_truth_tensor(torch, actual, ref_bytes):
    """Item k's first-run bytes read as ``actual``'s dtype and shape (checked before launch)."""
    return ref_bytes.view(actual.dtype).reshape(actual.shape)


# numscope's own first-run copy stops here (the ULP analysis cap): a larger
# copy would double the output's GPU memory.
_NUMSCOPE_COPY_MAX_NUMEL = 16_000_000


def _numscope_snapshot(t):
    """A first-run copy for numscope, byte for byte (_clone_bytes), or None past the cap."""
    import torch
    return _clone_bytes(torch, t) if t.numel() <= _NUMSCOPE_COPY_MAX_NUMEL else None


def _numscope_first_runs(pairs, live, post, *, relaunched) -> list:
    """numscope's pairs with ``actual`` the output's first run. A pair without
    its own copy reads the live output when nothing relaunched it, else the
    repeat's first-run copy; with neither, ``actual`` is a ValueError."""
    out = []
    for index, snap, expected_raw, ok in pairs:
        if snap is None:
            t = live[index]
            first = post[index] if post is not None and index < len(post) else None
            if not relaunched:
                snap = t
            elif first is not None:
                snap = first.view(t.dtype).reshape(t.shape)
            else:
                snap = ValueError(
                    f"outputs[{index}] has {t.numel()} elements, past the "
                    f"{_NUMSCOPE_COPY_MAX_NUMEL}-element cap on numscope's own "
                    "first-run copy, and a repeat or benchmark relaunched it "
                    "before the analysis, so its first-run bytes are not kept "
                    "and no case compares them; a repeat keeps them for the "
                    "outputs it judges (repeat.outputs)")
        out.append((index, snap, expected_raw, ok))
    return out


def numscope_truth_missing_text(k) -> str:
    """One producer, so the MCP chunker can regenerate it with the caller's item number."""
    return (f"numscope.truth: item {k} recorded no outputs (it failed before "
            "its first run completed), so no case compares with it")


def _run_numscope(ns, torch, pairs, result: dict, *, truth=None,
                  refs=None) -> None:
    """Analyse the collected pairs and attach the block, after the verdict is
    fixed. A pair with no expected_raw compares with ``truth``'s item k; if k
    failed before its first run, those cases go and ``error`` says why."""
    rec = None
    if truth is not None:
        rec = refs[0]["references"].get(truth["item"]) if refs else None
        if rec is None:
            ns.error = numscope_truth_missing_text(truth["item"])
    for index, actual, expected_raw, ok in pairs:
        if isinstance(actual, Exception):
            if expected_raw is not None or rec is not None:
                ns.note_error(f"outputs[{index}]", actual, truth=(
                    "expected" if expected_raw is not None
                    else numscope_truth_label(truth["item"])))
            continue
        if expected_raw is not None:
            _numscope_analyze_output(ns, torch, index, actual, expected_raw, ok)
            continue
        if rec is None:
            continue
        label = numscope_truth_label(truth["item"])
        try:
            want = _numscope_truth_tensor(torch, actual, rec["outputs"][index])
        except Exception as exc:      # noqa: BLE001 — advisory layer
            ns.note_error(f"outputs[{index}]", exc)
            continue
        ns.analyze(f"outputs[{index}]", actual, want, None, truth=label)
    ns.attach(result, "run_cubin", truth_echo=truth)


NUMSCOPE_KEYS = frozenset({"max_cases", "html", "bitwise", "truth"})


NUMSCOPE_TRUTH_KEYS = frozenset({"item", "outputs"})


def numscope_truth_label(k: int) -> str:
    """The one spelling of a case whose truth is item ``k``'s first run (the MCP chunker rewrites it)."""
    return f"item {k} first run"


def check_numscope_truth_spec(truth, *, label: str = "payload.numscope") -> None:
    """``{"item": k, "outputs"?: [i, ...]}``; torch-free, the router runs it too."""
    if not isinstance(truth, dict) or "item" not in truth:
        raise ValueError(
            f"{label}.truth must be {{item: <index of an earlier item of "
            f"this batch>, outputs?: [output index, ...]}}, got {truth!r}")
    unknown = sorted(set(truth) - NUMSCOPE_TRUTH_KEYS)
    if unknown:
        raise ValueError(f"{label}.truth has unknown keys {unknown}; allowed "
                         f"keys: {sorted(NUMSCOPE_TRUTH_KEYS)}")
    k = truth["item"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f"{label}.truth.item must be an EARLIER item of this "
                         f"batch (an item index), got {k!r}")
    outs = truth.get("outputs")
    if outs is not None and (
            not isinstance(outs, list) or not outs
            or any(isinstance(i, bool) or not isinstance(i, int) or i < 0
                   for i in outs)
            or len(set(outs)) != len(outs)):
        raise ValueError(f"{label}.truth.outputs must be a non-empty list of "
                         f"distinct output indices, got {outs!r}")


def numscope_truth_outputs(truth, outputs_norm, *,
                           label: str = "payload.numscope") -> list:
    """The outputs compared with item k: the named ones, else every output
    without ``expected``. One truth per case: naming an output that has
    ``expected`` is refused, as is a truth left with no output."""
    k = truth["item"]
    n = len(outputs_norm)
    with_expected = {i for i, o in enumerate(outputs_norm)
                     if o.get("expected") is not None}
    outs = truth.get("outputs")
    if outs is None:
        outs = [i for i in range(n) if i not in with_expected]
        if not outs:
            raise ValueError(
                f"{label}.truth: every output has expected, so none is left "
                f"to compare with item {k} (one truth per case): drop "
                f"numscope.truth, or drop expected from the outputs item {k} "
                "should be the truth of")
        return outs
    bad = [i for i in outs if i >= n]
    if bad:
        raise ValueError(f"{label}.truth.outputs must be output indices below "
                         f"{n} (this item has {n} output{'' if n == 1 else 's'})"
                         f", got {outs}")
    both = sorted(i for i in outs if i in with_expected)
    if both:
        names = ", ".join(f"outputs[{i}]" for i in both)
        raise ValueError(
            f"{label}.truth: {names} has expected and numscope.truth names "
            f"item {k} for it too; one truth per case: drop it from "
            "numscope.truth.outputs (its case then compares with expected), "
            "or drop its expected")
    return list(outs)


def check_numscope_truth_reference(k, n_ref_outputs, outs, *,
                                   label: str = "payload.numscope") -> None:
    """Item ``k`` must have each output this item compares with it."""
    n = int(n_ref_outputs)
    bad = [i for i in outs if i >= n]
    if bad:
        raise ValueError(
            f"{label}.truth: item {k} has {n} output{'' if n == 1 else 's'}, "
            f"and this item compares outputs {bad}: the cases pair the "
            "outputs by index, so list in numscope.truth.outputs only the "
            "indices both items have")


def output_bytes_cap(payload) -> int:
    """The most bytes this payload's outputs may total: the process's cap
    (KBOX_ONE_OFF_MAX_OUTPUT_BYTES), or a larger one the payload names as ``max_output_bytes``.
    Only the MCP boundary writes that key, for a caller above the person tier under an
    operator's KBOX_MCP_MAX_OUTPUT_BYTES, and it refuses the key in a caller's item, so every
    other payload keeps the process's cap."""
    cap = _max_total_output_bytes()
    raised = payload.get("max_output_bytes") if isinstance(payload, dict) else None
    if isinstance(raised, int) and not isinstance(raised, bool) and raised > cap:
        return min(raised, 1024 ** 4)
    return cap


def total_output_refusal(total_out: int, cap: "int | None" = None):
    """The words for an item whose outputs request more than ``cap``, which is this process's
    cap (KBOX_ONE_OFF_MAX_OUTPUT_BYTES) unless the item has a raised one (output_bytes_cap), or
    None. The worker checks the resolved outputs at bind; the MCP router checks their literal
    sizes at submit (mcp/validate.py), so a run that must fail starts no GPU container."""
    max_out = _max_total_output_bytes() if cap is None else cap
    if total_out > max_out:
        return (f"resolved outputs request {total_out} bytes total "
                f"(cap {max_out}); shrink the specs")
    return None


def _check_total_output_bytes(torch, os_, cap=None) -> None:
    def _elem_size(dt):
        if not isinstance(dt, torch.dtype):
            dt = getattr(torch, str(dt).replace("torch.", ""), torch.float32)
        return torch.empty(0, dtype=dt).element_size()
    why = total_output_refusal(sum(int(count) * _elem_size(dt) for dt, count in os_), cap)
    if why is not None:
        raise ValueError(why)
