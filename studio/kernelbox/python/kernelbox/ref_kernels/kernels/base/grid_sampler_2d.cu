
static __device__ float grid_unnormalize(float coord, unsigned int size, int align) {
    return align
        ? (coord + 1.0f) * (float)(size - 1u) * 0.5f
        : ((coord + 1.0f) * (float)size - 1.0f) * 0.5f;
}

static __device__ float grid_clip(float coord, unsigned int size) {
    if (coord < 0.0f) return 0.0f;
    float hi = (float)(size - 1u);
    return coord > hi ? hi : coord;
}

static __device__ float grid_reflect(float coord, unsigned int size, int align) {
    if (size <= 1u) return 0.0f;
    float minv = align ? 0.0f : -0.5f;
    float span = align ? (float)(size - 1u) : (float)size;
    coord = fabsf(coord - minv);
    float extra = fmodf(coord, span);
    int flips = (int)floorf(coord / span);
    return (flips & 1) ? (minv + span - extra) : (minv + extra);
}

static __device__ float grid_project(float coord, unsigned int size, int padding_mode, int align) {
    if (padding_mode == 1) return grid_clip(coord, size);
    if (padding_mode == 2) return grid_clip(grid_reflect(coord, size, align), size);
    return coord;
}

static __device__ float grid_read(
    const float *input, unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int n, unsigned int c, int y, int x, int padding_mode, int align
) {
    float yy = (float)y;
    float xx = (float)x;
    if (padding_mode == 0) {
        if (x < 0 || x >= (int)W || y < 0 || y >= (int)H) return 0.0f;
        return input[n*C*H*W + c*H*W + (unsigned int)y*W + (unsigned int)x];
    }
    if (padding_mode == 2) {
        xx = grid_reflect(xx, W, align);
        yy = grid_reflect(yy, H, align);
    }
    x = (int)grid_clip(xx, W);
    y = (int)grid_clip(yy, H);
    return input[n*C*H*W + c*H*W + (unsigned int)y*W + (unsigned int)x];
}

static __device__ float grid_cubic_w(float x) {
    const float A = -0.75f;
    x = fabsf(x);
    if (x <= 1.0f) return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
    return 0.0f;
}

extern "C" __global__ void k(
    const float *input, const float *grid, float *output,
    unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int oH, unsigned int oW,
    int interpolation_mode, int padding_mode, int align_corners
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW, oh = (idx / oW) % oH;
    unsigned int c = (idx / (oW * oH)) % C;
    unsigned int n = idx / (oW * oH * C);
    float gx = grid[n*oH*oW*2 + oh*oW*2 + ow*2 + 0];
    float gy = grid[n*oH*oW*2 + oh*oW*2 + ow*2 + 1];
    float ix = grid_unnormalize(gx, W, align_corners);
    float iy = grid_unnormalize(gy, H, align_corners);
    if (interpolation_mode != 2) {
        ix = grid_project(ix, W, padding_mode, align_corners);
        iy = grid_project(iy, H, padding_mode, align_corners);
    }
    if (!isfinite(ix) || !isfinite(iy)) { output[idx] = 0.0f; return; }

    if (interpolation_mode == 1) {
        int x = (int)floorf(ix + 0.5f);
        int y = (int)floorf(iy + 0.5f);
        output[idx] = grid_read(
            input, N, C, H, W, n, c, y, x, padding_mode, align_corners);
        return;
    }

    int x0 = (int)floorf(ix), y0 = (int)floorf(iy);
    float xf = ix - x0, yf = iy - y0;
    if (interpolation_mode == 2) {
        float outv = 0.0f;
        for (int yy = -1; yy <= 2; ++yy) {
            float wy = grid_cubic_w((float)(y0 + yy) - iy);
            for (int xx = -1; xx <= 2; ++xx) {
                float wx = grid_cubic_w((float)(x0 + xx) - ix);
                outv += grid_read(
                    input, N, C, H, W, n, c, y0 + yy, x0 + xx,
                    padding_mode, align_corners) * wx * wy;
            }
        }
        output[idx] = outv;
        return;
    }

    int x1 = x0 + 1, y1 = y0 + 1;
    float v00 = grid_read(
        input, N, C, H, W, n, c, y0, x0, padding_mode, align_corners);
    float v01 = grid_read(
        input, N, C, H, W, n, c, y0, x1, padding_mode, align_corners);
    float v10 = grid_read(
        input, N, C, H, W, n, c, y1, x0, padding_mode, align_corners);
    float v11 = grid_read(
        input, N, C, H, W, n, c, y1, x1, padding_mode, align_corners);
    output[idx] = (1-yf)*(1-xf)*v00 + (1-yf)*xf*v01 + yf*(1-xf)*v10 + yf*xf*v11;
}
