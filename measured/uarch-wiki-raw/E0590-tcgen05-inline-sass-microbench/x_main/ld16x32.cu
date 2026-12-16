extern "C" __global__ void k(unsigned* out, unsigned t) {
    unsigned a, b, c[2], d[2];
    asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x1.b32 {%0}, [%1], 7;" : "=r"(a) : "r"(t));
    asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x2.b32 {%0,%1}, [%2], 16;" : "=r"(c[0]), "=r"(c[1]) : "r"(t));
    asm volatile("tcgen05.ld.sync.aligned.16x64b.x1.b32 {%0}, [%1];" : "=r"(b) : "r"(t));
    asm volatile("tcgen05.st.sync.aligned.16x32bx2.x2.b32 [%0], 5, {%1,%2};" :: "r"(t), "r"(a), "r"(b));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    out[threadIdx.x] = a + b + c[0] + c[1];
}
