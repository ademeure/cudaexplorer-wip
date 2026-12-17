"""L2 flush for the GPU-wall fallback benchmark: a 256 MiB scratch buffer, allocated on first
use, touched before a launch. Not a cold preparation: plain loads
leave a kernel's evict_last lines in L2, so such results say ``l2_prep: "fallback"``."""
from __future__ import annotations

import torch


_L2_FLUSH_SIZE = 256 * 1024 * 1024  # 256 MiB
_l2_flush_buf = None


def _get_l2_flush_buf():
    global _l2_flush_buf
    if _l2_flush_buf is None:
        _l2_flush_buf = torch.empty(
            _L2_FLUSH_SIZE // 4, dtype=torch.int32, device="cuda")
    return _l2_flush_buf


def _l2_flush(count=1, dirty=False):
    """Touch the buffer ``count`` times, asynchronously; ``dirty`` reads and writes (keepdim
    forces write-back), else read-only."""
    buf = _get_l2_flush_buf()
    for _ in range(count):
        if dirty:
            torch.max(buf, dim=0, keepdim=True)
        else:
            torch.max(buf)
