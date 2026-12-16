
  // shfl.bfly for sum/prod, integer-encoded redux for max/min.
  #define SUM_WARP_REDUCE(acc) do {       _Pragma("unroll")       for (int _off = 16; _off > 0; _off >>= 1) {           float _o;           asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"                        : "=f"(_o) : "f"(acc), "r"(_off));           asm("add.rn.f32 %0, %0, %1;" : "+f"(acc) : "f"(_o));       }   } while(0)
  #define PROD_WARP_REDUCE(acc) do {       _Pragma("unroll")       for (int _off = 16; _off > 0; _off >>= 1) {           float _o;           asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"                        : "=f"(_o) : "f"(acc), "r"(_off));           asm("mul.rn.f32 %0, %0, %1;" : "+f"(acc) : "f"(_o));       }   } while(0)
  #define MAX_WARP_REDUCE(acc) do {       unsigned int _b = __float_as_uint(acc);       _b = (_b & 0x80000000u) ? ~_b : (_b | 0x80000000u);       asm volatile("redux.sync.max.u32 %0, %0, 0xffffffff;" : "+r"(_b));       _b = (_b & 0x80000000u) ? (_b & 0x7FFFFFFFu) : ~_b;       acc = __uint_as_float(_b);   } while(0)
  #define MIN_WARP_REDUCE(acc) do {       unsigned int _b = __float_as_uint(acc);       _b = (_b & 0x80000000u) ? ~_b : (_b | 0x80000000u);       asm volatile("redux.sync.min.u32 %0, %0, 0xffffffff;" : "+r"(_b));       _b = (_b & 0x80000000u) ? (_b & 0x7FFFFFFFu) : ~_b;       acc = __uint_as_float(_b);   } while(0)

