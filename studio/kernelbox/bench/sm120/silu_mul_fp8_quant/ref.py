"""Reference: y = silu(gate) * up in float64, then per-group-of-128 FP8
e4m3 quantization with scale = max(amax, 1e-10) / 448 (DeepSeek-V3's
per_token_group_quant). Returns the e4m3 codes and the group scales."""
import numpy as np

E4M3_MAX = 448.0
GROUP = 128


def e4m3_codes(v):
    """float -> e4m3 codes: round to nearest, ties to even, saturate at
    448; -0 keeps its sign bit (0x80), as the hardware conversion does."""
    v = np.clip(np.asarray(v, dtype=np.float64), -E4M3_MAX, E4M3_MAX)
    e = np.floor(np.log2(np.maximum(np.abs(v), 2.0 ** -6)))
    q = 2.0 ** (e - 3)
    r = np.abs(np.rint(v / q) * q)
    m = np.floor(np.log2(np.maximum(r, 2.0 ** -6)))
    normal = r >= 2.0 ** -6
    code = np.where(normal, (m + 7) * 8 + (r / 2.0 ** m - 1) * 8, r / 2.0 ** -9)
    return (np.rint(code).astype(np.uint8) | (np.signbit(v) << 7).astype(np.uint8))


def silu_mul_fp8_quant(args, p):
    gu, _, _, T, I = args
    gu = gu.reshape(T, 2 * I)
    q = np.empty((T, I), dtype=np.uint8)
    scale = np.empty((T, I // GROUP), dtype=np.float32)
    for r0 in range(0, T, 1024):                  # 1024 rows at a time
        rows = gu[r0:r0 + 1024].astype(np.float64)
        g, u = rows[:, :I], rows[:, I:]
        with np.errstate(over="ignore"):
            y = (g / (1.0 + np.exp(-g)) * u).reshape(len(rows), I // GROUP, GROUP)
        s = np.maximum(np.abs(y).max(axis=2), 1e-10) / E4M3_MAX
        q[r0:r0 + 1024] = e4m3_codes(y / s[:, :, None]).reshape(len(rows), I)
        scale[r0:r0 + 1024] = s
    return [q.reshape(-1), scale.reshape(-1)]
