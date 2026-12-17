"""The compact per-launch sample encoding of a benchmark reply (``benchmark.samples``): int32 ns
per launch, little-endian, zlib then base64. Stdlib only, so the phase dither
(:mod:`kerneltools.phase_dither`) and KernelBox's benchmark formatting share one codec."""
from __future__ import annotations

import base64
import math
import struct
import zlib

# Past it the encoder keeps every k-th, k = ceil(total / MAX_BENCH_SAMPLES).
MAX_BENCH_SAMPLES = 8192
_I32_MAX = 2**31 - 1
_SAMPLES_HEAD = {"unit": "ns", "per": "launch", "order": "launch"}
_SAMPLES_WIRE = {"encoding": "zlib+b64", "dtype": "<i4"}


def encode_samples(samples_ms):
    """``samples_ms`` as the wire dict: int32 ns, little-endian, zlib then base64; ``stride`` k
    keeps samples[0::k] so ``count`` <= :data:`MAX_BENCH_SAMPLES`. A time int32 ns cannot hold
    (>= ~2.147 s, or non-finite) raises ValueError, never clamped."""
    total = len(samples_ms)
    stride = _samples_stride(total)
    vals = []
    for ms in samples_ms[::stride]:
        ns = float(ms) * 1e6
        if not (math.isfinite(ns) and -_I32_MAX - 1 <= round(ns) <= _I32_MAX):
            raise ValueError(f"a sample of {ms!r} ms does not fit int32 ns")
        vals.append(round(ns))
    raw = struct.pack(f"<{len(vals)}i", *vals)
    return {**_SAMPLES_HEAD, "count": len(vals), "total": total,
            "stride": stride, **_SAMPLES_WIRE,
            "data": base64.b64encode(zlib.compress(raw)).decode("ascii")}


def _samples_stride(total):
    return max(1, -(-total // MAX_BENCH_SAMPLES))


def decode_samples(d):
    """The ms floats an :func:`encode_samples` dict holds, or None for anything else (another
    unit, encoding, dtype, stride, count, or bad data). Never raises."""
    try:
        if not isinstance(d, dict) or any(
                d.get(k) != v for k, v in {**_SAMPLES_HEAD, **_SAMPLES_WIRE}.items()):
            return None
        count, total, stride = d.get("count"), d.get("total"), d.get("stride")
        if not all(type(x) is int for x in (count, total, stride)) \
                or total < 0 or stride != _samples_stride(total) \
                or count != -(-total // stride):
            return None
        data = d.get("data")
        # zlib's worst case for 4 * count bytes, as base64: bounds the input
        # as max_length bounds output.
        zmax = 4 * count + (4 * count >> 10) + 64
        if not isinstance(data, str) or len(data) > 4 * (zmax // 3 + 1):
            return None
        z = zlib.decompressobj()
        # One byte past the implied size is a mismatch.
        raw = z.decompress(base64.b64decode(data, validate=True), 4 * count + 1)
        if len(raw) != 4 * count or not z.eof or z.unused_data:
            return None
        return [v / 1e6 for v in struct.unpack(f"<{count}i", raw)]
    except Exception:                                    # noqa: BLE001 — never raise
        return None
