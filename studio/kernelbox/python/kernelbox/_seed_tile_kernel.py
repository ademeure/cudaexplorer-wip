"""Lazily compiled GPU implementation of seed_patterns._tile_fill."""
from functools import lru_cache


@lru_cache(maxsize=1)
def get_kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(dst, tile, count, SPAN: tl.constexpr, STRIDE: tl.constexpr,
               BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        rep = i // SPAN
        shift = tl.where(rep == 0, 0, ((rep + 1) * STRIDE) % SPAN)
        src = (i % SPAN + SPAN - shift) % SPAN
        value = tl.load(tile + src)
        tl.store(dst + i, value, i < count)

    return kernel


def fill_tile(dst, tile, count, span, stride):
    get_kernel()[((count + 4095) // 4096,)](
        dst, tile, count, span, stride, 4096)
