#pragma OPENCL FP_CONTRACT OFF

__kernel void extract_highlights(
    __global const float *source,
    __global float *mask,
    __global float *highlights,
    const float low,
    const float width,
    const float gain)
{
    const size_t pixel = get_global_id(0);
    const float3 rgb = vload3(pixel, source);
    const float luminance = (rgb.x * 0.2126f + rgb.y * 0.7152f) + rgb.z * 0.0722f;
    const float t = clamp((luminance - low) / width, 0.0f, 1.0f);
    const float weight = t * t * (3.0f - 2.0f * t);
    mask[pixel] = weight;
    vstore3(rgb * (weight * gain), pixel, highlights);
}
