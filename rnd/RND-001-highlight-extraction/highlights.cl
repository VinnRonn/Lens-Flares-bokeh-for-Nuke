#pragma OPENCL FP_CONTRACT OFF

__kernel void extract_highlights(
    __global const float *source,
    __global float *mask,
    __global float *highlights,
    const float low,
    const float width,
    const float gain,
    const float red_weight,
    const float green_weight,
    const float blue_weight,
    const int write_mask)
{
    const size_t pixel = get_global_id(0);
    const float3 rgb = vload3(pixel, source);
    const float luminance = (rgb.x * red_weight + rgb.y * green_weight) + rgb.z * blue_weight;
    const float t = clamp((luminance - low) / width, 0.0f, 1.0f);
    const float weight = t * t * (3.0f - 2.0f * t);
    if (write_mask)
        mask[pixel] = weight;
    vstore3(rgb * (weight * gain), pixel, highlights);
}
