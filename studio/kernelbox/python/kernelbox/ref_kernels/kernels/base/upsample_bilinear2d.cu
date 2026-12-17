extern "C" __global__ void aten_upsample_bilinear2d(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int iH, unsigned int iW,
    unsigned int oH, unsigned int oW, int align_corners,
    int use_scale_factors, float scale_h, float scale_w
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW;
    unsigned int oh = (idx / oW) % oH;
    unsigned int c = (idx / (oW * oH)) % C;
    unsigned int n = idx / (oW * oH * C);
    /* aten precomputes the h/w ratio, then multiplies by the dst index
       (area_pixel_compute_scale -> area_pixel_compute_source_index). The
       grouping matters: (oh*(iH-1))/(oH-1) can land on a different floor()
       cell than oh*((iH-1)/(oH-1)) — e.g. f64 55*(31.0/55) = 30.999... vs
       exactly 31 — selecting different interpolation neighbors than the
       reference around NaN/inf special values. Mirror aten's order exactly
       (incl. 1.0/scale computed in double, as compute_scales_value does). */
    float rh = align_corners
        ? (oH > 1 ? (float)(iH - 1) / (float)(oH - 1) : 0.0f)
        : (use_scale_factors ? (float)(1.0 / scale_h)
                             : (float)iH / (float)oH);
    float rw = align_corners
        ? (oW > 1 ? (float)(iW - 1) / (float)(oW - 1) : 0.0f)
        : (use_scale_factors ? (float)(1.0 / scale_w)
                             : (float)iW / (float)oW);
    float h = align_corners ? rh * (float)oh
                            : rh * ((float)oh + 0.5f) - 0.5f;
    float w = align_corners ? rw * (float)ow
                            : rw * ((float)ow + 0.5f) - 0.5f;
    if (h < 0.0f) h = 0.0f;
    if (w < 0.0f) w = 0.0f;
    int h0 = (int)floorf(h), w0 = (int)floorf(w);
    float hf = h - h0, wf = w - w0;
    int h1 = h0 + 1, w1 = w0 + 1;
    if (h0 < 0) h0 = 0; if (h0 >= (int)iH) h0 = (int)iH - 1;
    if (h1 < 0) h1 = 0; if (h1 >= (int)iH) h1 = (int)iH - 1;
    if (w0 < 0) w0 = 0; if (w0 >= (int)iW) w0 = (int)iW - 1;
    if (w1 < 0) w1 = 0; if (w1 >= (int)iW) w1 = (int)iW - 1;
    unsigned int base = n*C*iH*iW + c*iH*iW;
    float top = (1.0f - wf) * input[base + h0*iW + w0]
              + wf * input[base + h0*iW + w1];
    float bottom = (1.0f - wf) * input[base + h1*iW + w0]
                 + wf * input[base + h1*iW + w1];
    output[idx] = (1.0f - hf) * top + hf * bottom;
}
