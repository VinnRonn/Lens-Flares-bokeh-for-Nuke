#pragma OPENCL FP_CONTRACT OFF

__kernel void rasterize_aperture(
    __global float *psf,
    const int size,
    const float fixed_radius,
    const int blades,
    const float rotation,
    const float roundness,
    const int samples,
    const int grid_size,
    const float pupil_shift,
    const int radius_count)
{
    const int item = get_global_id(0);
    const int count = size * size;
    const int cell = item % count;
    const int profile = item / count;
    const int fields = grid_size * grid_size;
    const int field = profile % fields;
    const float radius = radius_count > 1 ? (float)(profile / fields) : fixed_radius;
    const int half_size = size / 2;
    const int x = cell % size - half_size;
    const int y = cell / size - half_size;
    const float sector = blades > 0 ? 6.283185307179586f / blades : 0.0f;
    const float inradius = radius * cos(sector * 0.5f);
    float2 pupil = (float2)(0.0f);
    if (grid_size > 1) {
        const float spacing = 2.0f / (grid_size - 1);
        const float2 field_point = (float2)(field % grid_size, field / grid_size);
        pupil = (radius * pupil_shift) * (field_point * spacing - 1.0f);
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

static float3 convolve_highlight_pixel(
    __global const float *highlights,
    __global const float *psf,
    const int x,
    const int y,
    const int width,
    const int height,
    const int size,
    const int grid_size,
    const int origin_x,
    const int origin_y,
    const int frame_width,
    const int frame_height)
{
    const int half_size = size / 2;
    float3 result = (float3)(0.0f);
    for (int ky = 0; ky < size; ++ky) {
        const int iy = y + half_size - ky;
        if (iy < origin_y || iy >= origin_y + height)
            continue;
        const float gy = field_coordinate(iy, frame_height, grid_size);
        for (int kx = 0; kx < size; ++kx) {
            const int ix = x + half_size - kx;
            if (ix < origin_x || ix >= origin_x + width)
                continue;
            const int cell = ky * size + kx;
            const float weight = grid_size == 1 ? psf[cell] :
                interpolate_weight(psf, cell, size * size, grid_size,
                    field_coordinate(ix, frame_width, grid_size), gy);
            if (weight > 0.0f)
                result += vload3((size_t)(iy - origin_y) * width + ix - origin_x, highlights) * weight;
        }
    }
    return result;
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
    vstore3(convolve_highlight_pixel(highlights, psf, x, y, width, height, size, grid_size, 0, 0, width, height),
            (size_t)y * width + x, output);
}

__kernel void convolve_highlights_tile(
    __global const float *highlights,
    __global const float *psf,
    __global float *output,
    const int width,
    const int height,
    const int size,
    const int grid_size,
    const int roi_x,
    const int roi_y,
    const int roi_width,
    const int tile_x,
    const int tile_y)
{
    const int ox = tile_x + get_global_id(0);
    const int oy = tile_y + get_global_id(1);
    const float3 rgb = convolve_highlight_pixel(
        highlights, psf, roi_x + ox, roi_y + oy, width, height, size, grid_size, 0, 0, width, height);
    vstore3(rgb, (size_t)oy * roi_width + ox, output);
}

__kernel void convolve_highlights_region(
    __global const float *highlights,
    __global const float *psf,
    __global float *output,
    const int width,
    const int height,
    const int size,
    const int grid_size,
    const int origin_x,
    const int origin_y,
    const int frame_width,
    const int frame_height,
    const int output_x,
    const int output_y)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const float3 rgb = convolve_highlight_pixel(
        highlights, psf, output_x + x, output_y + y, width, height, size, grid_size,
        origin_x, origin_y, frame_width, frame_height);
    vstore3(rgb, (size_t)y * get_global_size(0) + x, output);
}

static void convolve_depth_pixel(
    __global const float *highlights,
    __global const float *signed_radius,
    __global const float *psf,
    __global const float *depth,
    float3 *near_result,
    float3 *far_result,
    const int width,
    const int height,
    const int size,
    const int grid_size,
    const float max_radius,
    const int use_depth_visibility,
    const float focal_z,
    const float depth_tolerance,
    const int x,
    const int y,
    const int origin_x,
    const int origin_y,
    const int frame_width,
    const int frame_height)
{
    const size_t pixel = (size_t)y * width + x;
    const float destination_z = use_depth_visibility ? depth[pixel] : 0.0f;
    const int half_size = size / 2;
    const int count = size * size;
    const int stride = count * grid_size * grid_size;
    float3 near_rgb = (float3)(0.0f);
    float3 far_rgb = (float3)(0.0f);
    for (int ky = 0; ky < size; ++ky) {
        const int iy = y + half_size - ky;
        if (iy < 0 || iy >= height)
            continue;
        const float gy = field_coordinate(iy + origin_y, frame_height, grid_size);
        for (int kx = 0; kx < size; ++kx) {
            const int ix = x + half_size - kx;
            if (ix < 0 || ix >= width)
                continue;
            const size_t source = (size_t)iy * width + ix;
            const float signed_value = signed_radius[source];
            if (!isfinite(signed_value) || signed_value == 0.0f)
                continue;
            const float radius = fmin(fabs(signed_value), max_radius);
            const float upper = ceil(radius);
            if (radius == 0.0f || max(abs(ky - half_size), abs(kx - half_size)) > upper)
                continue;
            const float3 rgb = vload3(source, highlights);
            if (!any(rgb != 0.0f))
                continue;
            if (destination_z > focal_z) {
                const float source_z = depth[source];
                if (source_z > destination_z && source_z - destination_z > depth_tolerance)
                    continue;
            }
            const int lower = (int)radius;
            const int cell = ky * size + kx;
            const float gx = field_coordinate(ix + origin_x, frame_width, grid_size);
            const __global float *lo = psf + lower * stride;
            const __global float *hi = psf + (int)upper * stride;
            const float a = grid_size == 1 ? lo[cell] :
                interpolate_weight(lo, cell, count, grid_size, gx, gy);
            const float b = grid_size == 1 ? hi[cell] :
                interpolate_weight(hi, cell, count, grid_size, gx, gy);
            const float3 contribution = rgb * mix(a, b, radius - lower);
            if (signed_value < 0.0f)
                near_rgb += contribution;
            else
                far_rgb += contribution;
        }
    }
    *near_result = near_rgb;
    *far_result = far_rgb;
}

__kernel void convolve_depth_highlights(
    __global const float *highlights,
    __global const float *signed_radius,
    __global const float *psf,
    __global const float *depth,
    __global float *near_layer,
    __global float *far_layer,
    const int width,
    const int height,
    const int size,
    const int grid_size,
    const float max_radius,
    const int use_depth_visibility,
    const float focal_z,
    const float depth_tolerance)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    float3 near_rgb, far_rgb;
    convolve_depth_pixel(
        highlights, signed_radius, psf, depth, &near_rgb, &far_rgb,
        width, height, size, grid_size, max_radius, use_depth_visibility, focal_z,
        depth_tolerance, x, y, 0, 0, width, height);
    const size_t pixel = (size_t)y * width + x;
    vstore3(near_rgb, pixel, near_layer);
    vstore3(far_rgb, pixel, far_layer);
}

static float3 composite_bokeh_pixel(
    const float3 original, const float3 highlights, const float radius,
    const float3 near_rgb, const float3 far_rgb, const float gain)
{
    const float3 moved = radius != 0.0f ? highlights : (float3)(0.0f);
    const float3 softened = near_rgb + far_rgb;
    return original + gain * (softened - moved);
}

__kernel void composite_depth_region(
    __global const float *source,
    __global const float *highlights,
    __global const float *signed_radius,
    __global const float *psf,
    __global const float *depth,
    __global float *output,
    const int width,
    const int height,
    const int size,
    const int grid_size,
    const float max_radius,
    const float focal_z,
    const float depth_tolerance,
    const float gain,
    const int origin_x,
    const int origin_y,
    const int frame_width,
    const int frame_height,
    const int output_x,
    const int output_y)
{
    const int x = output_x + get_global_id(0) - origin_x;
    const int y = output_y + get_global_id(1) - origin_y;
    float3 near_rgb, far_rgb;
    convolve_depth_pixel(
        highlights, signed_radius, psf, depth, &near_rgb, &far_rgb,
        width, height, size, grid_size, max_radius, 1, focal_z,
        depth_tolerance, x, y, origin_x, origin_y, frame_width, frame_height);
    const size_t pixel = (size_t)y * width + x;
    const float3 rgb = composite_bokeh_pixel(
        vload3(pixel, source), vload3(pixel, highlights), signed_radius[pixel], near_rgb, far_rgb, gain);
    vstore3(rgb, get_global_id(1) * get_global_size(0) + get_global_id(0), output);
}

__kernel void composite_depth_bokeh(
    __global const float *source,
    __global const float *highlights,
    __global const float *signed_radius,
    __global const float *near_layer,
    __global const float *far_layer,
    __global float *output,
    const float gain)
{
    const size_t pixel = get_global_id(0);
    vstore3(composite_bokeh_pixel(
        vload3(pixel, source), vload3(pixel, highlights), signed_radius[pixel],
        vload3(pixel, near_layer), vload3(pixel, far_layer), gain), pixel, output);
}
