// donor1: one of each tcgen05 PTX form, to read ptxas's SASS spelling and encoding.
// Never meant to run correctly: built only for disassembly.
typedef unsigned long long u64;
__device__ __forceinline__ unsigned smem(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

extern "C" __global__ void __launch_bounds__(128, 1)
donor1(const unsigned* in, unsigned* out, u64 da, u64 db, unsigned idesc, unsigned sel)
{
    __shared__ __align__(1024) unsigned char sm[4096];
    __shared__ __align__(8) u64 bar;
    __shared__ unsigned tbase;
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(smem(&tbase)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(&bar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned t = tbase;
    unsigned r[8];
    for (int i = 0; i < 8; ++i) r[i] = in[threadIdx.x * 8 + i];
    if (threadIdx.x < 32) {
        asm volatile("{\n.reg .pred p, q;\nelect.sync _|p, 0xffffffff;\nsetp.ne.u32 q, %5, 0;\n"
            "@p tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.cta_group::1.kind::f16 [%0], [%4], %2, %3, q;\n"
            "@p tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%4], q;\n"
            "@p tcgen05.mma.cta_group::1.kind::mxf4.block_scale [%0], %1, %2, %3, [%4], [%4], q;\n"
            "@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%4], q;\n"
            "@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32 [%0], %1, %2, %3, [%4], [%4], q;\n"
            "@p tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, q, 3;\n"
            "@p tcgen05.mma.cta_group::1.kind::f16.collector::a::fill [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.cta_group::1.kind::f16.collector::a::lastuse [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.cta_group::1.kind::f16.collector::a::use [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.sp.cta_group::1.kind::f16 [%0], %1, %2, [%4], %3, q;\n"
            "@p tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.ws.cta_group::1.kind::f16.collector::b0::fill [%0], %1, %2, %3, q;\n"
            "@p tcgen05.mma.ws.cta_group::1.kind::f16.collector::b1::use [%0], %1, %2, %3, q;\n"
            "@p tcgen05.cp.cta_group::1.128x256b [%0], %1;\n"
            "@p tcgen05.cp.cta_group::1.128x128b [%0], %1;\n"
            "@p tcgen05.cp.cta_group::1.4x256b [%0], %1;\n"
            "@p tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
            "@p tcgen05.cp.cta_group::1.64x128b.warpx2::02_13 [%0], %1;\n"
            "@p tcgen05.cp.cta_group::1.64x128b.warpx2::01_23 [%0], %1;\n"
            "@p tcgen05.shift.cta_group::1.down [%0];\n"
            "@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%6];\n"
            "}\n"
            :: "r"(t), "l"(da), "l"(db), "r"(idesc), "r"(t + 64), "r"(sel), "r"(smem(&bar)) : "memory");
    }
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(t), "r"(r[0]) : "memory");
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" :: "r"(t+8), "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]) : "memory");
    asm volatile("tcgen05.st.sync.aligned.16x64b.x2.b32 [%0], {%1,%2};" :: "r"(t+16), "r"(r[0]),"r"(r[1]) : "memory");
    asm volatile("tcgen05.st.sync.aligned.16x128b.x1.b32 [%0], {%1,%2};" :: "r"(t+24), "r"(r[0]),"r"(r[1]) : "memory");
    asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1,%2,%3,%4};" :: "r"(t+32), "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]) : "memory");
    asm volatile("tcgen05.st.sync.aligned.16x32bx2.x2.b32 [%0], 4, {%1,%2};" :: "r"(t+40), "r"(r[0]),"r"(r[1]) : "memory");
    asm volatile("tcgen05.st.sync.aligned.32x32b.x2.unpack::16b.b32 [%0], {%1,%2};" :: "r"(t+48), "r"(r[0]),"r"(r[1]) : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    unsigned v[8];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v[0]) : "r"(t) : "memory");
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v[1]),"=r"(v[2]),"=r"(v[3]),"=r"(v[4]) : "r"(t+4) : "memory");
    asm volatile("tcgen05.ld.sync.aligned.16x64b.x1.b32 {%0}, [%1];" : "=r"(v[5]) : "r"(t+16) : "memory");
    asm volatile("tcgen05.ld.sync.aligned.16x128b.x1.b32 {%0,%1}, [%2];" : "=r"(v[6]),"=r"(v[7]) : "r"(t+24) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    unsigned w[8];
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]),"=r"(w[1]),"=r"(w[2]),"=r"(w[3]) : "r"(t+32) : "memory");
    asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x1.b32 {%0}, [%1], 2;" : "=r"(w[4]) : "r"(t+40) : "memory");
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.pack::16b.b32 {%0,%1}, [%2];" : "=r"(w[5]),"=r"(w[6]) : "r"(t+48) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    unsigned acc = 0;
    for (int i = 0; i < 8; ++i) acc += v[i] * (i + 1) + w[i % 7];
    out[threadIdx.x] = acc;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < 32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(t) : "memory");
}
