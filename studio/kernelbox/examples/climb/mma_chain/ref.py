"""The mma_chain reference: every warp's m16n8k16 F32 accumulate chain. Thread t reads A[t &
1023] (8 halves) and B[t & 1023] (4 halves), so 32 distinct warps tile the grid. Each lap adds 1
to the u32 word a.x, then runs 16 MMAs D = A.B + C in PTX's m16n8k16 .f16 fragment layout, each
the float64 product sum rounded once to float32."""
import numpy as np

LANES = np.arange(32)
G, T = LANES >> 2, LANES & 3


def _a_matrix(h):
    """(W, 32, 8) halves -> (W, 16, 16) A."""
    a = np.zeros(h.shape[:1] + (16, 16))
    for k, (dr, dc) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1),
                                  (0, 8), (0, 9), (8, 8), (8, 9))):
        a[:, G + dr, 2 * T + dc] = h[:, :, k]
    return a


def _b_matrix(h):
    """(W, 32, 4) halves -> (W, 16, 8) B (k x n)."""
    b = np.zeros(h.shape[:1] + (16, 8))
    for k, dk in enumerate((0, 1, 8, 9)):
        b[:, 2 * T + dk, G] = h[:, :, k]
    return b


def chain(args, p):
    A, B, _out, iters = args
    n_threads = int(p["sms"]) * int(p["ctas"]) * 128
    a16 = np.asarray(A, dtype=np.float16).reshape(32, 32, 8)
    a32 = a16.view(np.uint32).copy()  # (warps, lanes, words)
    b = _b_matrix(np.asarray(B, dtype=np.float16).reshape(32, 32, 4).astype(np.float64))
    acc = np.zeros((32, 16, 8), dtype=np.float32)
    for _ in range(int(iters)):
        a32[:, :, 0] += np.uint32(1)
        a = _a_matrix(a32.view(np.float16).astype(np.float64))
        prod = a @ b
        for _j in range(16):
            acc = (acc.astype(np.float64) + prod).astype(np.float32)
    d = np.empty((32, 32, 4), dtype=np.float32)
    for k, (dr, dc) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
        d[:, :, k] = acc[:, G + dr, 2 * T + dc]
    return np.tile(d.reshape(-1), n_threads // 1024 + 1)[: n_threads * 4]
