#pragma OPENCL FP_CONTRACT OFF

__kernel void rasterize_aperture(
    __global float *psf,
    const int size,
    const float radius,
    const int blades,
    const float rotation,
    const float roundness,
    const int samples,
    const int grid_size,
    const float pupil_shift)
{
    const int item = get_global_id(0);
    const int count = size * size;
    const int cell = item % count;
    const int field = item / count;
    const int half_size = size / 2;
    const int x = cell % size - half_size;
    const int y = cell / size - half_size;
    const float sector = blades > 0 ? 6.283185307179586f / blades : 0.0f;
    const float inradius = radius * cos(sector * 0.5f);
    float2 pupil = (float2)(0.0f);
    if (grid_size > 1) {
        const float spacing = 2.0f / (grid_size - 1);
        const float2 field_point = (float2)(field % grid_size, field / grid_size);
        pupil = pupil_shift * (field_point * spacing - 1.0f);
    }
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
            if (hypot(px, py) <= boundary + 1e-6f &&
                (grid_size == 1 || hypot(px - pupil.x, py - pupil.y) <= radius + 1e-6f))
                ++coverage;
        }
    }
    psf[item] = (float)coverage;
}

__kernel void normalize_psf(__global float *psf, const int count)
{
    // At most 33 x 33 weights per field position.
    psf += get_global_id(0) * count;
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

static float field_coordinate(const int index, const int length, const int grid_size)
{
    return length == 1 ? 0.5f * (grid_size - 1) :
        clamp((float)index * (grid_size - 1) / (length - 1), 0.0f, (float)(grid_size - 1));
}

static float interpolate_weight(
    __global const float *psf, const int cell, const int count, const int grid_size,
    const float gx, const float gy)
{
    const int x = min((int)gx, grid_size - 2);
    const int y = min((int)gy, grid_size - 2);
    const int index = (y * grid_size + x) * count + cell;
    const int next_row = index + grid_size * count;
    const float top = mix(psf[index], psf[index + count], gx - x);
    const float bottom = mix(psf[next_row], psf[next_row + count], gx - x);
    return mix(top, bottom, gy - y);
}

__kernel void convolve_highlights(
    __global const float *highlights,
    __global const float *psf,
    __global float *output,
    const int width,
    const int height,
    const int size,
    const int grid_size)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int half_size = size / 2;
    float3 result = (float3)(0.0f);
    for (int ky = 0; ky < size; ++ky) {
        const int iy = y + half_size - ky;
        if (iy < 0 || iy >= height)
            continue;
        const float gy = field_coordinate(iy, height, grid_size);
        for (int kx = 0; kx < size; ++kx) {
            const int ix = x + half_size - kx;
            if (ix < 0 || ix >= width)
                continue;
            const int cell = ky * size + kx;
            const float weight = grid_size == 1 ? psf[cell] :
                interpolate_weight(psf, cell, size * size, grid_size,
                    field_coordinate(ix, width, grid_size), gy);
            if (weight > 0.0f)
                result += vload3((size_t)iy * width + ix, highlights) * weight;
        }
    }
    vstore3(result, (size_t)y * width + x, output);
}
