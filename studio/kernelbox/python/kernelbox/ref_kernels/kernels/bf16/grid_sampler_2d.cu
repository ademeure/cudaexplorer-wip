#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             const __nv_bfloat16 *grid,
                             __nv_bfloat16 *output,
                             unsigned int N, unsigned int C,
                             unsigned int H, unsigned int W,
                             unsigned int oH, unsigned int oW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW, oh = (idx / oW) % oH;
    unsigned int c = (idx / (oW * oH)) % C;
    unsigned int n = idx / (oW * oH * C);
    float gx = __bfloat162float(grid[n*oH*oW*2 + oh*oW*2 + ow*2 + 0]);
    float gy = __bfloat162float(grid[n*oH*oW*2 + oh*oW*2 + ow*2 + 1]);
    float ix = ((gx + 1.0f) * (float)W - 1.0f) * 0.5f;
    float iy = ((gy + 1.0f) * (float)H - 1.0f) * 0.5f;
    int x0 = (int)floorf(ix), y0 = (int)floorf(iy);
    float xf = ix - (float)x0, yf = iy - (float)y0;
    int x1 = x0 + 1, y1 = y0 + 1;
    unsigned int plane = n*C*H*W + c*H*W;
    float v00 = (x0>=0&&x0<(int)W&&y0>=0&&y0<(int)H) ? __bfloat162float(input[plane + (unsigned int)y0*W + (unsigned int)x0]) : 0.0f;
    float v01 = (x1>=0&&x1<(int)W&&y0>=0&&y0<(int)H) ? __bfloat162float(input[plane + (unsigned int)y0*W + (unsigned int)x1]) : 0.0f;
    float v10 = (x0>=0&&x0<(int)W&&y1>=0&&y1<(int)H) ? __bfloat162float(input[plane + (unsigned int)y1*W + (unsigned int)x0]) : 0.0f;
    float v11 = (x1>=0&&x1<(int)W&&y1>=0&&y1<(int)H) ? __bfloat162float(input[plane + (unsigned int)y1*W + (unsigned int)x1]) : 0.0f;
    float a = fmaf(v01 - v00, xf, v00);
    float b = fmaf(v11 - v10, xf, v10);
    output[idx] = __float2bfloat16_rn(fmaf(b - a, yf, a));
}
