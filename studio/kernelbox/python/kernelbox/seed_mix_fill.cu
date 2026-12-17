// The device randbytes mix fill of kernelbox._seed_device. kernelbox/_fatbins.py builds this file
// into seed_mix_fill.fatbin, the generated file KernelBox loads: machine code (SASS) for each architecture
// it names and no PTX, so no driver ever compiles this kernel at its first use. Never edit the fatbin;
// change this file and run the producer again.
//
// Each row of `rows` is one segment of the host fill (kerneltools.seed_patterns.mix_randbytes_parts): its
// start and end in the buffer, its offsets into the pools a, b and c, and its flip byte (0 or 255). A
// segment's bytes are the xor of its three pool windows and its flip byte, as the host fill makes them.
extern "C" __global__ void seed_mix_fill(unsigned char *out, const unsigned char *a,
                                         const unsigned char *b, const unsigned char *c,
                                         const long long *rows, long long nrows)
{
    for (long long s = blockIdx.x; s < nrows; s += gridDim.x) {      // one block per segment
        const long long *r = rows + 6 * s;
        const unsigned char *pa = a + r[2], *pb = b + r[3], *pc = c + r[4];
        unsigned char flip = (unsigned char)r[5], *o = out + r[0];
        for (long long i = threadIdx.x; i < r[1] - r[0]; i += blockDim.x)
            o[i] = pa[i] ^ pb[i] ^ pc[i] ^ flip;
    }
}
