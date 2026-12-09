#pragma OPENCL FP_CONTRACT OFF

__kernel void render_ghosts(
    __global const float *ghosts,
    const uint ghost_count,
    __global float *output)
{
    const size_t x = get_global_id(0);
    const size_t y = get_global_id(1);
    float3 rgb = (float3)(0.0f);
    for (uint index = 0; index < ghost_count; ++index) {
        __global const float *ghost = ghosts + (size_t)index * 6;
        const float dx = (float)x - ghost[0];
        const float dy = (float)y - ghost[1];
        const float radius = ghost[2];
        if (fabs(dx) >= radius || fabs(dy) >= radius)
            continue;
        const float u = dx / radius;
        const float v = dy / radius;
        const float weight = fmax(0.0f, (1.0f - u * u) - v * v);
        rgb += (weight * weight) * vload3(0, ghost + 3);
    }
    vstore3(rgb, y * get_global_size(0) + x, output);
}

static float ray_weight(const float dx, const float dy, __global const float *row)
{
    const float u = fabs(dx * row[0] + dy * row[1]) / row[2];
    const float v = (dy * row[0] - dx * row[1]) / row[3];
    if (u >= 1.0f || fabs(v) >= 1.0f)
        return 0.0f;
    const float longitudinal = powr(fmax(0.0f, 1.0f - u), row[4]);
    const float transverse = fmax(0.0f, 1.0f - v * v);
    return (longitudinal * transverse) * transverse;
}

__kernel void render_diffraction(
    __global const float *rows,
    const uint spike_count,
    const uint has_streak,
    const float source_x,
    const float source_y,
    __global float *output)
{
    const size_t x = get_global_id(0);
    const size_t y = get_global_id(1);
    const float dx = (float)x - source_x;
    const float dy = (float)y - source_y;
    float3 rgb = (float3)(0.0f);
    if (spike_count) {
        float weight = 0.0f;
        for (uint index = 0; index < spike_count; ++index)
            weight = fmax(weight, ray_weight(dx, dy, rows + index * 8));
        rgb = weight * vload3(0, rows + 5);
    }
    if (has_streak) {
        __global const float *streak = rows + spike_count * 8;
        rgb += ray_weight(dx, dy, streak) * vload3(0, streak + 5);
    }
    vstore3(rgb, y * get_global_size(0) + x, output);
}
