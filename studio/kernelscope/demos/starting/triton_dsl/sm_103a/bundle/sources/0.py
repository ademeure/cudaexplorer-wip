import triton
import triton.language as tl
# This kernel was built with Triton and imported with its cubin, so its Python is read-only here.
# To bring your own: the Help menu, then "Bring a Triton or CuTe DSL kernel".
@triton.jit
def _combine(a, b):
    return a + b * 2.0


@triton.jit
def vadd_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    out = _combine(x, y)
    tl.store(out_ptr + offs, out, mask=mask)
