"""Pure CUDA/PTX string emitters shared by the FP32 and BF16 reference-kernel registries.

No torch or numpy dependency: these functions only emit CUDA C++ with inline
PTX for scalar Tier-1, vectorized Tier-2/3, and packed/f32-compute BF16 kernels.
"""

from __future__ import annotations

TILE_N = 4

# Packed bf16x2 constants (both 16-bit halves equal) for mov.b32 immediates.
BF16X2_ZERO = "0x00000000"       # 0.0f
BF16X2_HALF = "0x3F003F00"       # 0.5f
BF16X2_ONE = "0x3F803F80"        # 1.0f
BF16X2_TWO = "0x40004000"        # 2.0f
BF16X2_NEG_ONE = "0xBF80BF80"    # -1.0f
BF16X2_THREE = "0x40404040"      # 3.0f
BF16X2_SIX = "0x40C040C0"        # 6.0f
BF16X2_1_6 = "0x3E2A3E2A"        # 1/6
BF16X2_ALPHA = "0x3C233C23"      # 0.01 (leaky_relu alpha)
BF16X2_LOG2E = "0x3FB83FB8"      # log2(e)
BF16X2_GELU_C = "0x3D373D37"     # 0.044715
BF16X2_SQRT_2_PI = "0x3F4C3F4C"  # sqrt(2/pi)


# ---------------------------------------------------------------------------
# Tier 1 FP32 scalar PTX emitters
# ---------------------------------------------------------------------------

def elementwise_ptx(sig: str, in_ptrs: list[str], out_ptrs: list[str], body: str) -> str:
    """Emit a 1-element-per-thread N-input/M-output scalar PTX elementwise kernel."""
    parts = [
        'extern "C" __global__ void k(' + sig + ') {',
        '    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;',
    ]
    for p in in_ptrs:
        parts.append(f'    float {p}k;')
        parts.append(f'    asm volatile("ld.global.b32 %0, [%1];" : "=f"({p}k) : "l"({p} + i));')
    for p in out_ptrs:
        parts.append(f'    float {p}k;')
    parts.append('    ' + body.replace('\n', '\n    '))
    for p in out_ptrs:
        parts.append(f'    asm volatile("st.global.b32 [%0], %1;" :: "l"({p} + i), "f"({p}k));')
    parts.append('}')
    return '\n'.join(parts)


def unary_ptx(body: str) -> str:
    """Emit a 1-in/1-out scalar PTX kernel where `body` maps `x` -> `r`."""
    return elementwise_ptx(
        'const float *in0, float *out0, unsigned int n',
        ['in0'],
        ['out0'],
        'float x = in0k, r;\n' + body + '\nout0k = r;',
    )


def unary_scalar_ptx(body: str, extra: str = "") -> str:
    """Emit a scalar-parameterized unary PTX kernel where `body` maps `(x, s)` -> `r`."""
    return elementwise_ptx(
        'const float *in0, float *out0, float scalar, ' + extra + 'unsigned int n',
        ['in0'],
        ['out0'],
        'float x = in0k, s = scalar, r;\n' + body + '\nout0k = r;',
    )


def binary_ptx(body: str) -> str:
    """Emit a 2-in/1-out scalar PTX kernel where `body` maps `(a, b)` -> `r`."""
    return elementwise_ptx(
        'const float *in0, const float *in1, float *out0, unsigned int n',
        ['in0', 'in1'],
        ['out0'],
        'float a = in0k, b = in1k, r;\n' + body + '\nout0k = r;',
    )


def binary_alpha_ptx(body: str) -> str:
    """Emit a 2-in/1-out scalar PTX kernel with a trailing `float alpha` parameter."""
    return elementwise_ptx(
        'const float *in0, const float *in1, float *out0, float alpha, unsigned int n',
        ['in0', 'in1'],
        ['out0'],
        'float a = in0k, b = in1k, r;\n' + body + '\nout0k = r;',
    )


def bitwise_ptx(instr: str) -> str:
    """Emit a 1-element-per-thread int32 PTX bitwise binary kernel."""
    return (
        'extern "C" __global__ void k(const int *in0, const int *in1, int *out0, unsigned int n) {\n'
        '    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        '    int a, b, r;\n'
        '    asm volatile("ld.global.b32 %0, [%1];" : "=r"(a) : "l"(in0 + i));\n'
        '    asm volatile("ld.global.b32 %0, [%1];" : "=r"(b) : "l"(in1 + i));\n'
        f'    asm("{instr}.b32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));\n'
        '    asm volatile("st.global.b32 [%0], %1;" :: "l"(out0 + i), "r"(r));\n'
        '}'
    )


# ---------------------------------------------------------------------------
# Tier 2/3 FP32 vectorized PTX emitters (v4 loads/stores)
# ---------------------------------------------------------------------------

def vec_loads(
    ptr_name: str,
    arr_name: str,
    tile_n: int = TILE_N,
    *,
    ptx_type: str = "f32",
    reg: str = "f",
) -> str:
    """Emit `tile_n / 4` vectorized 128-bit loads from `ptr_name` into `arr_name`."""
    lines = []
    for chunk in range(tile_n // 4):
        base = chunk * 4
        lines.append(f'    asm volatile("ld.global.v4.{ptx_type} {{%0,%1,%2,%3}}, [%4];"')
        lines.append(f'                 : "={reg}"({arr_name}[{base}]), "={reg}"({arr_name}[{base+1}]),')
        lines.append(f'                   "={reg}"({arr_name}[{base+2}]), "={reg}"({arr_name}[{base+3}])')
        lines.append(f'                 : "l"({ptr_name} + i + {base}));')
    return '\n'.join(lines)


def vec_stores(
    ptr_name: str,
    arr_name: str,
    tile_n: int = TILE_N,
    *,
    ptx_type: str = "f32",
    reg: str = "f",
) -> str:
    """Emit `tile_n / 4` vectorized 128-bit stores of `arr_name` through `ptr_name`."""
    lines = []
    for chunk in range(tile_n // 4):
        base = chunk * 4
        lines.append(f'    asm volatile("st.global.v4.{ptx_type} [%0], {{%1,%2,%3,%4}};"')
        lines.append(f'                 :: "l"({ptr_name} + i + {base}),')
        lines.append(f'                    "{reg}"({arr_name}[{base}]), "{reg}"({arr_name}[{base+1}]),')
        lines.append(f'                    "{reg}"({arr_name}[{base+2}]), "{reg}"({arr_name}[{base+3}]));')
    return '\n'.join(lines)


def _vec_kernel(
    sig: str,
    decls: str,
    loads: str,
    loop_vars: str,
    body: str,
    stores: str,
    tile_n: int,
) -> str:
    assert tile_n % 4 == 0 and tile_n >= 4
    return (
        f'extern "C" __global__ void k({sig}) {{\n'
        f'    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * {tile_n};\n'
        '    if (i >= n) return;\n'
        f'    {decls}\n'
        + loads + '\n'
        '    #pragma unroll\n'
        f'    for (int k = 0; k < {tile_n}; k++) {{\n'
        f'        {loop_vars}\n'
        '        ' + body.replace('\n', '\n        ') + '\n'
        '        r[k] = rk;\n'
        '    }\n'
        + stores + '\n'
        '}'
    )


def unary_fast(body: str, tile_n: int = TILE_N) -> str:
    """Emit a 128-bit vectorized unary FP32 kernel over `tile_n` elements per thread."""
    return _vec_kernel(
        'const float *in0, float *out0, unsigned int n',
        f'float x[{tile_n}], r[{tile_n}];',
        vec_loads('in0', 'x', tile_n),
        'float xk = x[k], rk;',
        body,
        vec_stores('out0', 'r', tile_n),
        tile_n,
    )


def unary_scalar_fast(body: str, tile_n: int = TILE_N, scalars: str = "") -> str:
    """Emit a 128-bit vectorized unary+scalar FP32 kernel over `tile_n` elements."""
    return _vec_kernel(
        'const float *in0, float *out0, float scalar, ' + scalars + 'unsigned int n',
        f'float x[{tile_n}], r[{tile_n}];',
        vec_loads('in0', 'x', tile_n),
        'float xk = x[k], s = scalar, rk;',
        body,
        vec_stores('out0', 'r', tile_n),
        tile_n,
    )


def binary_fast(body: str, tile_n: int = TILE_N, scalars: str = "") -> str:
    """Emit a 128-bit vectorized binary FP32 kernel over `tile_n` elements per thread."""
    return _vec_kernel(
        'const float *in0, const float *in1, float *out0, ' + scalars + 'unsigned int n',
        f'float a[{tile_n}], b[{tile_n}], r[{tile_n}];',
        vec_loads('in0', 'a', tile_n) + '\n' + vec_loads('in1', 'b', tile_n),
        'float ak = a[k], bk = b[k], rk;',
        body,
        vec_stores('out0', 'r', tile_n),
        tile_n,
    )


def vec_elementwise(sig: str, in_ptrs: list[str], out_ptrs: list[str], body: str) -> str:
    """Emit an N-input/M-output 128-bit vectorized FP32 elementwise kernel."""
    parts = [
        'extern "C" __global__ void k(' + sig + ') {',
        '    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;',
        '    if (i >= n) return;',
    ]
    for p in in_ptrs:
        parts.append(f'    float {p}_v[4];')
        parts.append('    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"')
        parts.append(f'                 : "=f"({p}_v[0]), "=f"({p}_v[1]), "=f"({p}_v[2]), "=f"({p}_v[3])')
        parts.append(f'                 : "l"({p} + i));')
    for p in out_ptrs:
        parts.append(f'    float {p}_v[4];')
    parts.append('    #pragma unroll')
    parts.append('    for (int k = 0; k < 4; k++) {')
    for p in in_ptrs:
        parts.append(f'        float {p}k = {p}_v[k];')
    for p in out_ptrs:
        parts.append(f'        float {p}k;')
    parts.append('        ' + body.replace('\n', '\n        '))
    for p in out_ptrs:
        parts.append(f'        {p}_v[k] = {p}k;')
    parts.append('    }')
    for p in out_ptrs:
        parts.append('    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"')
        parts.append(f'                 :: "l"({p} + i), "f"({p}_v[0]), "f"({p}_v[1]), "f"({p}_v[2]), "f"({p}_v[3]));')
    parts.append('}')
    return '\n'.join(parts)


def bitwise_fast(instr: str, tile_n: int = TILE_N) -> str:
    """Emit a 128-bit vectorized int32 PTX bitwise binary kernel."""
    assert tile_n % 4 == 0 and tile_n >= 4
    vloads = [
        vec_loads(src, arr, tile_n, ptx_type="b32", reg="r")
        for src, arr in (("in0", "a"), ("in1", "b"))
    ]
    vstores = vec_stores("out0", "r", tile_n, ptx_type="b32", reg="r")
    return (
        'extern "C" __global__ void k(const int *in0, const int *in1, int *out0, unsigned int n) {\n'
        f'    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * {tile_n};\n'
        '    if (i >= n) return;\n'
        f'    int a[{tile_n}], b[{tile_n}], r[{tile_n}];\n'
        + '\n'.join(vloads) + '\n'
        '    #pragma unroll\n'
        f'    for (int k = 0; k < {tile_n}; k++) {{\n'
        f'        asm("{instr}.b32 %0, %1, %2;" : "=r"(r[k]) : "r"(a[k]), "r"(b[k]));\n'
        '    }\n'
        + vstores + '\n'
        '}'
    )


# ---------------------------------------------------------------------------
# BF16 f32-compute and packed bf16x2 PTX emitters
# ---------------------------------------------------------------------------

def bf16_elementwise_f32(sig: str, in_ptrs: list[str], out_ptrs: list[str], body: str) -> str:
    """Emit an 8-element/thread N-in/M-out BF16 kernel with f32 compute."""
    parts = [
        '#include <cuda_bf16.h>',
        'extern "C" __global__ void k(' + sig + ') {',
        '    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;',
        '    if (i >= n) return;',
    ]
    for p in in_ptrs:
        parts.append(f'    unsigned int {p}_p0, {p}_p1, {p}_p2, {p}_p3;')
        parts.append('    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"')
        parts.append(f'                 : "=r"({p}_p0), "=r"({p}_p1), "=r"({p}_p2), "=r"({p}_p3)')
        parts.append(f'                 : "l"({p} + i));')
        parts.append(f'    float {p}_f[8];')
        parts.append('    {')
        parts.append('      __nv_bfloat162 pp;')
        for j, reg in enumerate(['p0', 'p1', 'p2', 'p3']):
            parts.append(
                f'      pp = *(__nv_bfloat162*)&{p}_{reg};'
                f' {p}_f[{j*2}] = __low2float(pp); {p}_f[{j*2+1}] = __high2float(pp);'
            )
        parts.append('    }')
    for q in out_ptrs:
        parts.append(f'    float {q}_f[8];')
    parts.append('    #pragma unroll')
    parts.append('    for (int k = 0; k < 8; k++) {')
    for p in in_ptrs:
        parts.append(f'        float {p}k = {p}_f[k];')
    for q in out_ptrs:
        parts.append(f'        float {q}k;')
    parts.append('        ' + body.replace('\n', '\n        '))
    for q in out_ptrs:
        parts.append(f'        {q}_f[k] = {q}k;')
    parts.append('    }')
    for q in out_ptrs:
        parts.append(f'    __nv_bfloat162 {q}_pp0 = __floats2bfloat162_rn({q}_f[0], {q}_f[1]);')
        parts.append(f'    __nv_bfloat162 {q}_pp1 = __floats2bfloat162_rn({q}_f[2], {q}_f[3]);')
        parts.append(f'    __nv_bfloat162 {q}_pp2 = __floats2bfloat162_rn({q}_f[4], {q}_f[5]);')
        parts.append(f'    __nv_bfloat162 {q}_pp3 = __floats2bfloat162_rn({q}_f[6], {q}_f[7]);')
        parts.append('    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::')
        parts.append(f'                 "l"({q} + i),')
        parts.append(f'                 "r"(*(unsigned int*)&{q}_pp0), "r"(*(unsigned int*)&{q}_pp1),')
        parts.append(f'                 "r"(*(unsigned int*)&{q}_pp2), "r"(*(unsigned int*)&{q}_pp3));')
    parts.append('}')
    return '\n'.join(parts)


def bf16_unary_f32(body: str) -> str:
    """Emit a BF16 unary kernel where `body` maps `float xk` -> `float rk`."""
    return bf16_elementwise_f32(
        'const __nv_bfloat16 *in0, __nv_bfloat16 *out0, unsigned int n',
        ['in0'],
        ['out0'],
        body.replace('xk', 'in0k').replace('rk', 'out0k'),
    )


def bf16_binary_f32(body: str) -> str:
    """Emit a BF16 binary kernel where `body` maps `float ak, bk` -> `float rk`."""
    return bf16_elementwise_f32(
        'const __nv_bfloat16 *in0, const __nv_bfloat16 *in1,'
        ' __nv_bfloat16 *out0, unsigned int n',
        ['in0', 'in1'],
        ['out0'],
        body.replace('ak', 'in0k').replace('bk', 'in1k').replace('rk', 'out0k'),
    )


def bf16_ternary_f32(body: str) -> str:
    """Emit a BF16 ternary kernel where `body` maps `ak, bk, ck` -> `rk`."""
    return bf16_elementwise_f32(
        'const __nv_bfloat16 *in0, const __nv_bfloat16 *in1,'
        ' const __nv_bfloat16 *in2, __nv_bfloat16 *out0, unsigned int n',
        ['in0', 'in1', 'in2'],
        ['out0'],
        body.replace('ak', 'in0k').replace('bk', 'in1k')
        .replace('ck', 'in2k').replace('rk', 'out0k'),
    )


def bf16_binary_packed(instr: str) -> str:
    """Emit a BF16 binary kernel executing 4 packed bf16x2 instructions per thread."""
    return (
        '#include <cuda_bf16.h>\n'
        'extern "C" __global__ void k(const __nv_bfloat16 *in0,\n'
        '                              const __nv_bfloat16 *in1,\n'
        '                              __nv_bfloat16 *out0,\n'
        '                              unsigned int n) {\n'
        '    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;\n'
        '    if (i >= n) return;\n'
        '    unsigned int a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;\n'
        '    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"\n'
        '                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "l"(in0 + i));\n'
        '    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"\n'
        '                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "l"(in1 + i));\n'
        f'    asm("{instr} %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(b0));\n'
        f'    asm("{instr} %0, %1, %2;" : "=r"(r1) : "r"(a1), "r"(b1));\n'
        f'    asm("{instr} %0, %1, %2;" : "=r"(r2) : "r"(a2), "r"(b2));\n'
        f'    asm("{instr} %0, %1, %2;" : "=r"(r3) : "r"(a3), "r"(b3));\n'
        '    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"\n'
        '                 :: "l"(out0 + i), "r"(r0), "r"(r1), "r"(r2), "r"(r3));\n'
        '}'
    )


def bf16_unary_packed_body(body: str, *, consts: str = "") -> str:
    """Emit a BF16 unary kernel over 4 packed input pairs `x0..x3` -> `r0..r3`."""
    return (
        '#include <cuda_bf16.h>\n'
        'extern "C" __global__ void k(const __nv_bfloat16 *in0,\n'
        '                              __nv_bfloat16 *out0,\n'
        '                              unsigned int n) {\n'
        '    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;\n'
        '    if (i >= n) return;\n'
        '    unsigned int x0, x1, x2, x3, r0, r1, r2, r3;\n'
        '    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"\n'
        '                 : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "l"(in0 + i));\n'
        + consts
        + body
        + '    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"\n'
        '                 :: "l"(out0 + i), "r"(r0), "r"(r1), "r"(r2), "r"(r3));\n'
        '}'
    )


def bf16_unary_packed(instr: str) -> str:
    """Emit a BF16 unary kernel executing 4 packed bf16x2 instructions per thread."""
    return bf16_unary_packed_body(
        ''.join(f'    asm("{instr} %0, %1;" : "=r"(r{k}) : "r"(x{k}));\n' for k in range(4))
    )


def bf16_packed_chain(const_names_bits: list[tuple[str, str]], per_pair: str) -> str:
    """Emit a packed bf16x2 unary kernel sharing initialized `mov.b32` constants."""
    consts = ''.join(
        f'    unsigned int {name};\n'
        f'    asm("mov.b32 %0, {bits};" : "=r"({name}));\n'
        for name, bits in const_names_bits
    )
    return bf16_unary_packed_body(''.join(per_pair.format(k=k) for k in range(4)), consts=consts)


def bf16_unary_const_packed(instr: str, bits: str) -> str:
    """Emit a BF16 unary kernel applying a bf16x2 instruction against a constant."""
    return bf16_packed_chain(
        [("c", bits)],
        f'    asm("{instr} %0, %1, %2;" : "=r"(r{{k}}) : "r"(x{{k}}), "r"(c));\n',
    )
