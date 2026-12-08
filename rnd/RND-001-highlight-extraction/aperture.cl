#pragma OPENCL FP_CONTRACT OFF

__kernel void rasterize_aperture(
    __global float *psf,
    const int size,
    const float radius,
    const int blades,
    const float rotation,
    const float roundness,
    const int samples)
{
    const int cell = get_global_id(0);
    const int half_size = size / 2;
    const int x = cell % size - half_size;
    const int y = cell / size - half_size;
    const float sector = blades > 0 ? 6.283185307179586f / blades : 0.0f;
    const float inradius = radius * cos(sector * 0.5f);
    int coverage = 0;
    for (int sy = 0; sy < samples; ++sy) {
        const float py = y + (sy + 0.5f) / samples - 0.5f;
        for (int sx = 0; sx < samples; ++sx) {
            const float px = x + (sx + 0.5f) / samples - 0.5f;
            float boundary = radius;
            if (blades > 0 && roundness < 1.0f) {
                const float theta = atan2(py, px) - rotation;
                const float phase = theta - sector * (floor(theta / sector) + 0.5f);
                const float polygon_radius = inradius / cos(phase);
                boundary = polygon_radius + roundness * (radius - polygon_radius);
            }
            coverage += hypot(px, py) <= boundary + 1e-6f;
        }
    }
    psf[cell] = (float)coverage;
}

__kernel void normalize_psf(__global float *psf, const int count)
{
    // At most 33 x 33 weights. This runs once before the image convolution.
    float total = 0.0f;
    for (int i = 0; i < count; ++i)
        total += psf[i];
    if (total == 0.0f) {
        psf[count / 2] = 1.0f;
        return;
    }
    for (int i = 0; i < count; ++i)
        psf[i] /= total;
}

__kernel void convolve_highlights(
    __global const float *highlights,
    __global const float *psf,
    __global float *output,
    const int width,
    const int height,
    const int size)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int half_size = size / 2;
    float3 result = (float3)(0.0f);
    for (int ky = 0; ky < size; ++ky) {
        const int iy = y + half_size - ky;
        if (iy < 0 || iy >= height)
            continue;
        for (int kx = 0; kx < size; ++kx) {
            const int ix = x + half_size - kx;
            const float weight = psf[ky * size + kx];
            if (ix >= 0 && ix < width && weight > 0.0f)
                result += vload3((size_t)iy * width + ix, highlights) * weight;
        }
    }
    vstore3(result, (size_t)y * width + x, output);
}
