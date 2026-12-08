#pragma OPENCL FP_CONTRACT OFF

__kernel void circle_of_confusion(
    __global const float *depth,
    __global float *signed_radius,
    const float focal_z,
    const float focus_z,
    const float scale,
    const float limit)
{
    const size_t pixel = get_global_id(0);
    const float z = depth[pixel];
    float radius = 0.0f;
    if (z > focal_z)
        radius = isinf(z) ? scale : scale * ((z - focus_z) / z);
    signed_radius[pixel] = clamp(radius, -limit, limit);
}
