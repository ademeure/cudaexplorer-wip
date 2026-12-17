"""Reference: RMSNorm then per-token dynamic FP8 e4m3 quantization (vLLM's
rms_norm_dynamic_per_token_quant), in float64. Returns the e4m3 codes and
the per-token scales."""
import numpy as np

E4M3_MAX = 448.0
MIN_SCALE = 1.0 / (448.0 * 512.0)   # vLLM's floor on a per-token scale


def e4m3_codes(v):
    """float -> e4m3 codes: round to nearest, ties to even, saturate at
    448; -0 keeps its sign bit (0x80), as the hardware conversion does."""
    v = np.clip(np.asarray(v, dtype=np.float64), -E4M3_MAX, E4M3_MAX)
    e = np.floor(np.log2(np.maximum(np.abs(v), 2.0 ** -6)))
    q = 2.0 ** (e - 3)                  # 3 mantissa bits; subnormal step 2^-9
    r = np.abs(np.rint(v / q) * q)
    m = np.floor(np.log2(np.maximum(r, 2.0 ** -6)))
    normal = r >= 2.0 ** -6
    code = np.where(normal, (m + 7) * 8 + (r / 2.0 ** m - 1) * 8, r / 2.0 ** -9)
    return (np.rint(code).astype(np.uint8) | (np.signbit(v) << 7).astype(np.uint8))


def rmsnorm_fp8_quant(args, p):
    x, w, _, _, T, D, eps = args
    x = x.reshape(T, D)
    w = w.astype(np.float64)
    q = np.empty((T, D), dtype=np.uint8)
    scale = np.empty(T, dtype=np.float32)
    for r0 in range(0, T, 1024):                  # 1024 rows at a time
        xr = x[r0:r0 + 1024].astype(np.float64)
        rstd = 1.0 / np.sqrt(np.mean(xr * xr, axis=1, keepdims=True) + eps)
        y = xr * rstd * w
        s = np.maximum(np.max(np.abs(y), axis=1) / E4M3_MAX, MIN_SCALE)
        q[r0:r0 + 1024] = e4m3_codes(y / s[:, None])
        scale[r0:r0 + 1024] = s
    return [q.reshape(-1), scale]
