#pragma OPENCL FP_CONTRACT OFF

__kernel void accumulate_spectral_band(
    __global const float *bands, __global const float *psf, __global float *output,
    const int band_count, const int band, const int size,
    const float red, const float green, const float blue)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int width = get_global_size(0);
    const int height = get_global_size(1);
    const int half_size = size / 2;
    float value = 0.0f;
    for (int row = 0; row < size; ++row) {
        const int sy = y + half_size - row;
        if (sy < 0 || sy >= height)
            continue;
        for (int col = 0; col < size; ++col) {
            const int sx = x + half_size - col;
            if (sx >= 0 && sx < width)
                value += bands[((size_t)sy * width + sx) * band_count + band] * psf[row * size + col];
        }
    }
    const size_t pixel = (size_t)y * width + x;
    const float3 previous = band == 0 ? (float3)(0.0f) : vload3(pixel, output);
    vstore3(previous + value * (float3)(red, green, blue), pixel, output);
}
