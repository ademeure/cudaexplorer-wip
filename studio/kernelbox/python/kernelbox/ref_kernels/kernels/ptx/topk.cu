extern "C" __global__ void k(
    const float *input, float *values, unsigned int rows, unsigned int cols, unsigned int topk
) {
    unsigned int row = blockIdx.x;
    const float *ri = input + row * cols;
    float *rv = values + row * topk;
    unsigned int used[256];
    for (unsigned int i = 0; i < topk; i++) {
        float best;
        asm("mov.b32 %0, 0xff800000;" : "=f"(best));  // -inf
        unsigned int best_j = 0;
        for (unsigned int j = 0; j < cols; j++) {
            float v;
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(ri + j));
            int already = 0;
            for (unsigned int p = 0; p < i; p++) if (used[p] == j) { already = 1; break; }
            bool take = !already && ((v > best) || (v != v && best == best));
            if (take) { best = v; best_j = j; }
        }
        used[i] = best_j;
        asm volatile("st.global.b32 [%0], %1;" :: "l"(rv + i), "f"(best));
    }
}
