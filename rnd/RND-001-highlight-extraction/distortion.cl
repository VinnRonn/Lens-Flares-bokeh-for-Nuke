#pragma OPENCL FP_CONTRACT OFF

static float2 brown_conrady(
    const float2 point, const float k1, const float k2, const float k3,
    const float p1, const float p2, float *radial, float *r2)
{
    const float x = point.x;
    const float y = point.y;
    const float xx = x * x;
    const float yy = y * y;
    const float xy = x * y;
    *r2 = xx + yy;
    *radial = ((k3 * *r2 + k2) * *r2 + k1) * *r2 + 1.0f;
    return (float2)((x * *radial + (2.0f * p1) * xy) + p2 * (*r2 + 2.0f * xx),
                    (y * *radial + p1 * (*r2 + 2.0f * yy)) + (2.0f * p2) * xy);
}

static float2 inverse_brown_conrady(
    const float2 target, const float k1, const float k2, const float k3,
    const float p1, const float p2)
{
    float2 point = target;
    for (int step = 0; step <= 12; ++step) {
        float radial, r2;
        const float2 error = brown_conrady(point, k1, k2, k3, p1, p2, &radial, &r2) - target;
        if (all(fabs(error) <= 2e-7f))
            return point;
        if (step == 12 || !all(isfinite(error)))
            break;
        const float x = point.x;
        const float y = point.y;
        const float slope = (3.0f * k3 * r2 + 2.0f * k2) * r2 + k1;
        const float j00 = (radial + (2.0f * slope) * (x * x)) + ((2.0f * p1) * y + (6.0f * p2) * x);
        const float j01 = ((2.0f * slope) * (x * y) + (2.0f * p1) * x) + (2.0f * p2) * y;
        const float j11 = (radial + (2.0f * slope) * (y * y)) + ((6.0f * p1) * y + (2.0f * p2) * x);
        const float det = j00 * j11 - j01 * j01;
        if (!(det > 1e-8f) || !isfinite(det))
            break;
        point -= (float2)(j11 * error.x - j01 * error.y, j00 * error.y - j01 * error.x) / det;
    }
    return (float2)(NAN);
}

static float3 distortion_tap(__global const float *rgb, const int2 pos, const int2 size)
{
    if (any(pos < 0) || any(pos >= size))
        return (float3)(0.0f);
    return vload3((size_t)pos.y * size.x + pos.x, rgb);
}

static float3 distortion_sample(__global const float *rgb, const float2 pos, const int2 size)
{
    if (!all(isfinite(pos)) || any(pos <= -1.0f) || any(pos >= convert_float2(size)))
        return (float3)(0.0f);
    const int2 base = convert_int2_rtn(pos);
    const float2 t = pos - convert_float2(base);
    const float3 top = distortion_tap(rgb, base, size) * (1.0f - t.x)
                       + distortion_tap(rgb, base + (int2)(1, 0), size) * t.x;
    const float3 bottom = distortion_tap(rgb, base + (int2)(0, 1), size) * (1.0f - t.x)
                          + distortion_tap(rgb, base + (int2)(1, 1), size) * t.x;
    return top * (1.0f - t.y) + bottom * t.y;
}

__kernel void warp_distortion(
    __global const float *rgb, __global float *output,
    const float k1, const float k2, const float k3, const float p1, const float p2,
    const float cx, const float cy, const float sx, const float sy, const float ix, const float iy,
    const int inverse)
{
    const int2 pos = (int2)(get_global_id(0), get_global_id(1));
    const int2 size = (int2)(get_global_size(0), get_global_size(1));
    const float2 center = (float2)(cx, cy);
    const float2 scale = (float2)(sx, sy);
    const float2 normalized = (convert_float2(pos) - center) * (float2)(ix, iy);
    float radial, r2;
    const float2 sample_pos = inverse
        ? inverse_brown_conrady(normalized, k1, k2, k3, p1, p2)
        : brown_conrady(normalized, k1, k2, k3, p1, p2, &radial, &r2);
    const float3 color = distortion_sample(rgb, sample_pos * scale + center, size);
    vstore3(color, (size_t)pos.y * size.x + pos.x, output);
}

__kernel void warp_stmap(
    __global const float *rgb, __global const float *stmap, __global float *output,
    const int width, const int height)
{
    const size_t index = get_global_id(0);
    const float2 uv = vload2(index, stmap);
    const float2 pos = (float2)(uv.x * (width - 1), (1.0f - uv.y) * (height - 1));
    vstore3(distortion_sample(rgb, pos, (int2)(width, height)), index, output);
}
