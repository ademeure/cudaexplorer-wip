
  // Use a shuffle network for every architecture. This is lower-risk than
  // relying on arch-specific f32 redux.sync encodings.
  #define _SHFL_RED(acc, OP) do {       _Pragma("unroll")       for (int _off = 16; _off > 0; _off >>= 1) {           float _o; asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"                                  : "=f"(_o) : "f"(acc), "r"(_off));           asm(OP " %0, %0, %1;" : "+f"(acc) : "f"(_o));       } } while(0)
  #define WARP_RED_SUM(acc)  _SHFL_RED(acc, "add.rn.f32")
  #define WARP_RED_PROD(acc) _SHFL_RED(acc, "mul.rn.f32")
  #define WARP_RED_MAX(acc)  _SHFL_RED(acc, "max.NaN.f32")
  #define WARP_RED_MIN(acc)  _SHFL_RED(acc, "min.NaN.f32")

