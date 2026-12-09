#pragma OPENCL FP_CONTRACT OFF

__kernel void chromatic_blur(
    __global const float *rgb, __global float *output,
    __global const float *red, __global const float *green, __global const float *blue,
    const int red_size, const int green_size, const int blue_size)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int width = get_global_size(0);
    const int height = get_global_size(1);
    for (int channel = 0; channel < 3; ++channel) {
        __global const float *psf = channel == 0 ? red : (channel == 1 ? green : blue);
        const int size = channel == 0 ? red_size : (channel == 1 ? green_size : blue_size);
        const int half_size = size / 2;
        float value = 0.0f;
        for (int row = 0; row < size; ++row) {
            const int sy = y + half_size - row;
            if (sy < 0 || sy >= height)
                continue;
            for (int col = 0; col < size; ++col) {
                const int sx = x + half_size - col;
                if (sx >= 0 && sx < width)
                    value += rgb[((size_t)sy * width + sx) * 3 + channel] * psf[row * size + col];
            }
        }
        output[((size_t)y * width + x) * 3 + channel] = value;
    }
}

__kernel void chromatic_scale(
    __global const float *rgb, __global float *output,
    const float cx, const float cy, const float ir, const float ig, const float ib)
{
    const int2 pos = (int2)(get_global_id(0), get_global_id(1));
    const int2 size = (int2)(get_global_size(0), get_global_size(1));
    const float2 center = (float2)(cx, cy);
    const float2 offset = convert_float2(pos) - center;
    const float3 red = distortion_sample(rgb, offset * ir + center, size);
    const float3 green = distortion_sample(rgb, offset * ig + center, size);
    const float3 blue = distortion_sample(rgb, offset * ib + center, size);
    vstore3((float3)(red.x, green.y, blue.z), (size_t)pos.y * size.x + pos.x, output);
}
