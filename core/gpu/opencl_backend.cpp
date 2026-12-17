#include "gpu/opencl_backend.h"
#include "bokeh/cat_eye.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <chrono>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#else
#include <dlfcn.h>
#endif

namespace opticalfx::gpu {
namespace {

constexpr const char* kKernel = R"CLC(
#pragma OPENCL FP_CONTRACT OFF
__kernel void extract_highlights(__global const float *source, __global float *mask,
    __global float *highlights, float low, float width, float gain,
    float red_weight, float green_weight, float blue_weight, int write_mask) {
    size_t pixel = get_global_id(0);
    float3 rgb = vload3(pixel, source);
    float luminance = (rgb.x * red_weight + rgb.y * green_weight) + rgb.z * blue_weight;
    float t = clamp((luminance - low) / width, 0.0f, 1.0f);
    float weight = t * t * (3.0f - 2.0f * t);
    if (write_mask) mask[pixel] = weight;
    vstore3(rgb * (weight * gain), pixel, highlights);
}
__kernel void convolve_bokeh(__global const float *source, __global const float *psf,
    __global float *output, int width, int height, int radius) {
    int pixel = (int)get_global_id(0);
    int x = pixel % width, y = pixel / width;
    int side = 2 * radius + 1;
    float3 sum = (float3)(0.0f);
    for (int dy = -radius; dy <= radius; ++dy) {
        int sy = y - dy;
        if (sy < 0 || sy >= height) continue;
        for (int dx = -radius; dx <= radius; ++dx) {
            int sx = x - dx;
            if (sx < 0 || sx >= width) continue;
            float weight = psf[(dy + radius) * side + dx + radius];
            sum += vload3((size_t)(sy * width + sx), source) * weight;
        }
    }
    vstore3(sum, (size_t)pixel, output);
}
__kernel void convolve_cat_eye(__global const float *source, __global const float *bank,
    __global float *output, int width, int height, int radius) {
    int pixel = (int)get_global_id(0);
    int x = pixel % width, y = pixel / width;
    int side = 2 * radius + 1, area = side * side;
    float3 sum = (float3)(0.0f);
    for (int dy = -radius; dy <= radius; ++dy) {
        int sy = y - dy;
        if (sy < 0 || sy >= height) continue;
        float gy = height == 1 ? 2.0f : (float)sy * (4.0f / (height - 1));
        int iy = min((int)gy, 3);
        float ty = gy - iy;
        for (int dx = -radius; dx <= radius; ++dx) {
            int sx = x - dx;
            if (sx < 0 || sx >= width) continue;
            float gx = width == 1 ? 2.0f : (float)sx * (4.0f / (width - 1));
            int ix = min((int)gx, 3);
            float tx = gx - ix;
            int offset = (dy + radius) * side + dx + radius;
            float tl = bank[(iy * 5 + ix) * area + offset];
            float tr = bank[(iy * 5 + ix + 1) * area + offset];
            float bl = bank[((iy + 1) * 5 + ix) * area + offset];
            float br = bank[((iy + 1) * 5 + ix + 1) * area + offset];
            float weight = (tl + tx * (tr - tl)) + ty *
                ((bl + tx * (br - bl)) - (tl + tx * (tr - tl)));
            sum += vload3((size_t)(sy * width + sx), source) * weight;
        }
    }
    vstore3(sum, (size_t)pixel, output);
}
__kernel void circle_of_confusion(__global const float *depth, __global float *coc,
    float focal_z, float focus_z, float scale, float infinity_coefficient,
    float limit, int infinite_focus) {
    size_t pixel = get_global_id(0);
    float z = depth[pixel];
    float radius = 0.0f;
    if (isinf(z) && z > 0.0f) radius = infinite_focus ? 0.0f : fmin(scale, limit);
    else if (isfinite(z) && z > focal_z) {
        radius = infinite_focus ? -infinity_coefficient / z :
            scale * ((z - focus_z) / z);
        radius = clamp(radius, -limit, limit);
    }
    coc[pixel] = radius;
}
__kernel void depth_layers(__global const float *highlights, __global const float *coc,
    __global const float *bank, __global const int *offsets, __global float *near_layer,
    __global float *far_layer, int width, int height, int max_radius, int grid,
    float radius_limit, __global const float *depth, int use_occlusion,
    float focal_z, float tolerance) {
    int pixel = (int)get_global_id(0);
    int x = pixel % width, y = pixel / width;
    float3 near_sum = (float3)(0.0f), far_sum = (float3)(0.0f);
    for (int dy = -max_radius; dy <= max_radius; ++dy) for (int dx = -max_radius; dx <= max_radius; ++dx) {
        int sx = x - dx, sy = y - dy;
        if (sx < 0 || sx >= width || sy < 0 || sy >= height) continue;
        int source = sy * width + sx;
        if (use_occlusion) {
            float source_z = depth[source], dest_z = depth[pixel];
            if (dest_z > focal_z && dest_z < source_z &&
                source_z - dest_z > tolerance) continue;
        }
        float signed_radius = coc[source];
        if (!isfinite(signed_radius) || signed_radius == 0.0f || radius_limit == 0.0f) continue;
        float radius = fmin(fabs(signed_radius), radius_limit);
        int lower = (int)floor(radius), upper = min(lower + 1, max_radius);
        float fraction = radius - lower;
        float gx = width == 1 ? 0.5f * (grid - 1) : (float)sx * ((float)(grid - 1) / (width - 1));
        float gy = height == 1 ? 0.5f * (grid - 1) : (float)sy * ((float)(grid - 1) / (height - 1));
        int ix = grid == 1 ? 0 : min((int)gx, grid - 2);
        int iy = grid == 1 ? 0 : min((int)gy, grid - 2);
        float tx = gx - ix, ty = gy - iy;
        float weights[2];
        for (int k = 0; k < 2; ++k) {
            int r = k == 0 ? lower : upper;
            if (abs(dx) > r || abs(dy) > r) { weights[k] = 0.0f; continue; }
            int side = 2 * r + 1, area = side * side;
            int pos = (dy + r) * side + dx + r;
            int base = offsets[r] + (iy * grid + ix) * area + pos;
            float tl = bank[base], tr = grid == 1 ? tl : bank[base + area];
            float bl = grid == 1 ? tl : bank[base + grid * area];
            float br = grid == 1 ? tl : bank[base + (grid + 1) * area];
            float top = tl + tx * (tr - tl), bottom = bl + tx * (br - bl);
            weights[k] = top + ty * (bottom - top);
        }
        float3 value = vload3((size_t)source, highlights) *
            (weights[0] + fraction * (weights[1] - weights[0]));
        if (signed_radius < 0.0f) near_sum += value; else far_sum += value;
    }
    vstore3(near_sum, (size_t)pixel, near_layer);
    vstore3(far_sum, (size_t)pixel, far_layer);
}
__kernel void chromatic_blur(__global const float *source, __global const float *psf,
    __global float *blurred, int width, int height, int4 offsets, int4 radii) {
    int pixel = (int)get_global_id(0);
    int x = pixel % width, y = pixel / width;
    for (int channel = 0; channel < 3; ++channel) {
        int radius = channel == 0 ? radii.x : channel == 1 ? radii.y : radii.z;
        int offset = channel == 0 ? offsets.x : channel == 1 ? offsets.y : offsets.z;
        int side = 2 * radius + 1;
        float sum = 0.0f;
        for (int row = 0; row < side; ++row) for (int col = 0; col < side; ++col) {
            int sx = x + col - radius, sy = y + row - radius;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height)
                sum += source[3 * (sy * width + sx) + channel] * psf[offset + row * side + col];
        }
        blurred[3 * pixel + channel] = sum;
    }
}
__kernel void chromatic_scale(__global const float *blurred, __global float *output,
    int width, int height, float4 inverse_scales, float2 center) {
    int pixel = (int)get_global_id(0);
    int x = pixel % width, y = pixel / width;
    for (int channel = 0; channel < 3; ++channel) {
        float inv = channel == 0 ? inverse_scales.x : channel == 1 ? inverse_scales.y : inverse_scales.z;
        float px = ((float)x - center.x) * inv + center.x;
        float py = ((float)y - center.y) * inv + center.y;
        float sum = 0.0f;
        if (isfinite(px) && isfinite(py) && px > -1.0f && py > -1.0f && px < width && py < height) {
            int ix = (int)floor(px), iy = (int)floor(py);
            float tx = px - ix, ty = py - iy;
            for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
                int sx = ix + dx, sy = iy + dy;
                if (sx >= 0 && sx < width && sy >= 0 && sy < height)
                    sum += (dx ? tx : 1.0f - tx) * (dy ? ty : 1.0f - ty) *
                        blurred[3 * (sy * width + sx) + channel];
            }
        }
        output[3 * pixel + channel] = sum;
    }
}
)CLC";

void Check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

#if defined(_WIN32)
using Module = HMODULE;
Module OpenModule() { return LoadLibraryA("OpenCL.dll"); }
void CloseModule(Module module) { FreeLibrary(module); }
void* Symbol(Module module, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(module, name));
}
#else
using Module = void*;
Module OpenModule() { return dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL); }
void CloseModule(Module module) { dlclose(module); }
void* Symbol(Module module, const char* name) { return dlsym(module, name); }
#endif

template <typename T> T Load(Module module, const char* name) {
    auto symbol = Symbol(module, name);
    if (!symbol) throw std::runtime_error(std::string("Missing OpenCL entry point: ") + name);
    return reinterpret_cast<T>(symbol);
}

}  // namespace

struct OpenClBackend::Impl {
    Module module = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_kernel bokeh_kernel = nullptr;
    cl_kernel cat_eye_kernel = nullptr;
    cl_kernel depth_kernel = nullptr;
    cl_kernel coc_kernel = nullptr;
    cl_kernel chromatic_blur_kernel = nullptr;
    cl_kernel chromatic_scale_kernel = nullptr;
    cl_device_id device = nullptr;

#define CL_ENTRY(name) decltype(&::name) name = nullptr
    CL_ENTRY(clGetPlatformIDs);
    CL_ENTRY(clGetDeviceIDs);
    CL_ENTRY(clGetDeviceInfo);
    CL_ENTRY(clCreateContext);
    CL_ENTRY(clCreateCommandQueue);
    CL_ENTRY(clCreateProgramWithSource);
    CL_ENTRY(clBuildProgram);
    CL_ENTRY(clGetProgramBuildInfo);
    CL_ENTRY(clCreateKernel);
    CL_ENTRY(clCreateBuffer);
    CL_ENTRY(clSetKernelArg);
    CL_ENTRY(clEnqueueWriteBuffer);
    CL_ENTRY(clEnqueueNDRangeKernel);
    CL_ENTRY(clEnqueueReadBuffer);
    CL_ENTRY(clReleaseMemObject);
    CL_ENTRY(clReleaseKernel);
    CL_ENTRY(clReleaseProgram);
    CL_ENTRY(clReleaseCommandQueue);
    CL_ENTRY(clReleaseContext);
#undef CL_ENTRY

    Impl() {
        try { Initialize(); }
        catch (...) { Cleanup(); throw; }
    }

    void Initialize() {
        module = OpenModule();
        if (!module) throw std::runtime_error("OpenCL loader unavailable");
#define LOAD(name) name = Load<decltype(name)>(module, #name)
        LOAD(clGetPlatformIDs); LOAD(clGetDeviceIDs); LOAD(clGetDeviceInfo);
        LOAD(clCreateContext); LOAD(clCreateCommandQueue);
        LOAD(clCreateProgramWithSource); LOAD(clBuildProgram); LOAD(clGetProgramBuildInfo);
        LOAD(clCreateKernel); LOAD(clCreateBuffer); LOAD(clSetKernelArg);
        LOAD(clEnqueueWriteBuffer); LOAD(clEnqueueNDRangeKernel); LOAD(clEnqueueReadBuffer);
        LOAD(clReleaseMemObject); LOAD(clReleaseKernel); LOAD(clReleaseProgram);
        LOAD(clReleaseCommandQueue); LOAD(clReleaseContext);
#undef LOAD
        cl_uint count = 0;
        Check(clGetPlatformIDs(0, nullptr, &count), "clGetPlatformIDs");
        if (count == 0) throw std::runtime_error("No OpenCL platform");
        std::vector<cl_platform_id> platforms(count);
        Check(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
        // Prefer NVIDIA, matching the prototype and Probe selection on hybrid machines.
        cl_device_id fallback = nullptr;
        for (auto platform : platforms) {
            cl_uint devices = 0;
            if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &devices) != CL_SUCCESS) continue;
            std::vector<cl_device_id> ids(devices);
            if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, devices, ids.data(), nullptr) != CL_SUCCESS) continue;
            for (auto id : ids) {
                if (!fallback) fallback = id;
                char vendor[256] = {};
                if (clGetDeviceInfo(id, CL_DEVICE_VENDOR, sizeof(vendor), vendor, nullptr) == CL_SUCCESS &&
                    std::string(vendor).find("NVIDIA") != std::string::npos) device = id;
            }
        }
        if (!device) device = fallback;
        if (!device) throw std::runtime_error("No OpenCL GPU device");
        cl_int error = 0;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
        Check(error, "clCreateContext");
        queue = clCreateCommandQueue(context, device, 0, &error);
        Check(error, "clCreateCommandQueue");
        const char* kernel_source = kKernel;
        program = clCreateProgramWithSource(context, 1, &kernel_source, nullptr, &error);
        Check(error, "clCreateProgramWithSource");
        error = clBuildProgram(program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
        if (error != CL_SUCCESS) {
            size_t size = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
            std::string log(size, '\0');
            if (size) clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
            throw std::runtime_error("clBuildProgram failed: " + log);
        }
        kernel = clCreateKernel(program, "extract_highlights", &error);
        Check(error, "clCreateKernel");
        bokeh_kernel = clCreateKernel(program, "convolve_bokeh", &error);
        Check(error, "clCreateKernel(convolve_bokeh)");
        cat_eye_kernel = clCreateKernel(program, "convolve_cat_eye", &error);
        Check(error, "clCreateKernel(convolve_cat_eye)");
        depth_kernel = clCreateKernel(program, "depth_layers", &error);
        Check(error, "clCreateKernel(depth_layers)");
        coc_kernel = clCreateKernel(program, "circle_of_confusion", &error);
        Check(error, "clCreateKernel(circle_of_confusion)");
        chromatic_blur_kernel = clCreateKernel(program, "chromatic_blur", &error);
        Check(error, "clCreateKernel(chromatic_blur)");
        chromatic_scale_kernel = clCreateKernel(program, "chromatic_scale", &error);
        Check(error, "clCreateKernel(chromatic_scale)");
    }

    void Cleanup() {
        if (depth_kernel) clReleaseKernel(depth_kernel);
        if (coc_kernel) clReleaseKernel(coc_kernel);
        if (cat_eye_kernel) clReleaseKernel(cat_eye_kernel);
        if (chromatic_scale_kernel) clReleaseKernel(chromatic_scale_kernel);
        if (chromatic_blur_kernel) clReleaseKernel(chromatic_blur_kernel);
        if (bokeh_kernel) clReleaseKernel(bokeh_kernel);
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
        if (module) CloseModule(module);
    }

    ~Impl() { Cleanup(); }
};

OpenClBackend::OpenClBackend() {
    // Keep ownership even when querying the device name throws.
    std::unique_ptr<Impl> impl(new Impl());
    char name[256] = {};
    Check(impl->clGetDeviceInfo(impl->device, CL_DEVICE_NAME, sizeof(name), name, nullptr),
          "clGetDeviceInfo");
    device_name_ = name;
    impl_ = impl.release();
}

OpenClBackend::~OpenClBackend() { delete impl_; }

std::vector<HighlightResult> OpenClBackend::ExtractHighlights(
    const std::vector<Vec3>& pixels, float low, float high, float gain,
    LinearRgbSpace space, TransferStats* stats) {
    if (stats) *stats = {};
    const float width = high - low;
    if (!std::isfinite(low) || !std::isfinite(high) || !std::isfinite(width) ||
        width <= 0 || !std::isfinite(gain) || gain < 0 ||
        (space != LinearRgbSpace::ACEScg && space != LinearRgbSpace::Rec709))
        throw std::invalid_argument("Invalid highlight parameters");
    if (pixels.empty()) return {};
    for (const Vec3& p : pixels)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("Expected finite RGB");
    if (pixels.size() > std::numeric_limits<size_t>::max() / (3 * sizeof(float)))
        throw std::overflow_error("Image too large");
    std::vector<float> source;
    source.reserve(pixels.size() * 3);
    for (const auto& p : pixels) { source.push_back(p.x); source.push_back(p.y); source.push_back(p.z); }
    std::vector<float> mask(pixels.size()), output(source.size());
    const size_t rgb_bytes = source.size() * sizeof(float);
    const size_t mask_bytes = mask.size() * sizeof(float);
    auto& api = *impl_;
    // Kernel arguments and the command queue are shared by calls on this backend.
    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    cl_int error = 0;
    cl_mem input = api.clCreateBuffer(api.context, CL_MEM_READ_ONLY, rgb_bytes, nullptr, &error);
    Check(error, "clCreateBuffer(input)");
    cl_mem weights = nullptr, result = nullptr;
    try {
        weights = api.clCreateBuffer(api.context, CL_MEM_WRITE_ONLY, mask_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(mask)");
        result = api.clCreateBuffer(api.context, CL_MEM_WRITE_ONLY, rgb_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(output)");
        auto start = std::chrono::steady_clock::now();
        Check(api.clEnqueueWriteBuffer(api.queue, input, CL_TRUE, 0, rgb_bytes, source.data(), 0, nullptr, nullptr), "upload");
        auto end = std::chrono::steady_clock::now();
        if (stats) { stats->uploaded_bytes = rgb_bytes; stats->upload_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
        const float r = space == LinearRgbSpace::ACEScg ? 0.2722287168f : 0.2126f;
        const float g = space == LinearRgbSpace::ACEScg ? 0.6740817658f : 0.7152f;
        const float b = space == LinearRgbSpace::ACEScg ? 0.0536895174f : 0.0722f;
        const cl_int write_mask = 1;
        Check(api.clSetKernelArg(api.kernel, 0, sizeof(input), &input), "arg source");
        Check(api.clSetKernelArg(api.kernel, 1, sizeof(weights), &weights), "arg mask");
        Check(api.clSetKernelArg(api.kernel, 2, sizeof(result), &result), "arg result");
        const float args[] = {low, width, gain, r, g, b};
        for (cl_uint i = 0; i < 6; ++i) Check(api.clSetKernelArg(api.kernel, i+3, sizeof(float), &args[i]), "arg scalar");
        Check(api.clSetKernelArg(api.kernel, 9, sizeof(write_mask), &write_mask), "arg write mask");
        const size_t global = pixels.size();
        Check(api.clEnqueueNDRangeKernel(api.queue, api.kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "kernel");
        start = std::chrono::steady_clock::now();
        Check(api.clEnqueueReadBuffer(api.queue, weights, CL_TRUE, 0, mask_bytes, mask.data(), 0, nullptr, nullptr), "read mask");
        Check(api.clEnqueueReadBuffer(api.queue, result, CL_TRUE, 0, rgb_bytes, output.data(), 0, nullptr, nullptr), "read rgb");
        end = std::chrono::steady_clock::now();
        if (stats) { stats->downloaded_bytes = mask_bytes + rgb_bytes; stats->download_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
    } catch (...) {
        if (result) api.clReleaseMemObject(result);
        if (weights) api.clReleaseMemObject(weights);
        api.clReleaseMemObject(input);
        throw;
    }
    api.clReleaseMemObject(result);
    api.clReleaseMemObject(weights);
    api.clReleaseMemObject(input);
    std::vector<HighlightResult> highlights;
    highlights.reserve(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i)
        highlights.push_back({mask[i], {output[3*i], output[3*i+1], output[3*i+2]}});
    return highlights;
}

std::vector<Vec3> OpenClBackend::RenderBokeh(const std::vector<Vec3>& pixels,
    int width, int height, const Aperture& aperture, float low, float high,
    float gain, LinearRgbSpace space, TransferStats* stats, float cat_eye) {
    if (stats) *stats = {};
    if (width <= 0 || height <= 0 || static_cast<size_t>(width) * height != pixels.size())
        throw std::invalid_argument("Invalid image dimensions");
    const float range = high - low;
    if (!std::isfinite(low) || !std::isfinite(high) || !std::isfinite(range) ||
        range <= 0 || !std::isfinite(gain) || gain < 0 ||
        (space != LinearRgbSpace::ACEScg && space != LinearRgbSpace::Rec709))
        throw std::invalid_argument("Invalid highlight parameters");
    for (const Vec3& p : pixels)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("Expected finite RGB");
    const CatEyeBank bank = BuildCatEyeBank(aperture, cat_eye);
    const Psf& psf = bank.psfs.front();
    std::vector<float> psf_weights;
    psf_weights.reserve(bank.psfs.size() * psf.weights.size());
    for (const Psf& entry : bank.psfs)
        psf_weights.insert(psf_weights.end(), entry.weights.begin(), entry.weights.end());
    if (pixels.size() > std::numeric_limits<size_t>::max() / (3 * sizeof(float)))
        throw std::overflow_error("Image too large");
    std::vector<float> source;
    source.reserve(pixels.size() * 3);
    for (const auto& p : pixels) { source.push_back(p.x); source.push_back(p.y); source.push_back(p.z); }
    std::vector<float> output(source.size());
    const size_t rgb_bytes = source.size() * sizeof(float);
    const size_t psf_bytes = psf_weights.size() * sizeof(float);
    auto& api = *impl_;
    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    cl_int error = 0;
    cl_mem input = nullptr, highlights = nullptr, weights = nullptr, result = nullptr;
    try {
        input = api.clCreateBuffer(api.context, CL_MEM_READ_ONLY, rgb_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(input)");
        highlights = api.clCreateBuffer(api.context, CL_MEM_READ_WRITE, rgb_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(highlights)");
        weights = api.clCreateBuffer(api.context, CL_MEM_READ_ONLY, psf_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(psf)");
        result = api.clCreateBuffer(api.context, CL_MEM_WRITE_ONLY, rgb_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(output)");
        auto start = std::chrono::steady_clock::now();
        Check(api.clEnqueueWriteBuffer(api.queue, input, CL_TRUE, 0, rgb_bytes, source.data(), 0, nullptr, nullptr), "upload rgb");
        Check(api.clEnqueueWriteBuffer(api.queue, weights, CL_TRUE, 0, psf_bytes, psf_weights.data(), 0, nullptr, nullptr), "upload psf");
        auto end = std::chrono::steady_clock::now();
        if (stats) { stats->uploaded_bytes = rgb_bytes + psf_bytes; stats->upload_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
        const float r = space == LinearRgbSpace::ACEScg ? 0.2722287168f : 0.2126f;
        const float g = space == LinearRgbSpace::ACEScg ? 0.6740817658f : 0.7152f;
        const float b = space == LinearRgbSpace::ACEScg ? 0.0536895174f : 0.0722f;
        const cl_int write_mask = 0;
        Check(api.clSetKernelArg(api.kernel, 0, sizeof(input), &input), "arg source");
        Check(api.clSetKernelArg(api.kernel, 1, sizeof(result), &result), "arg unused mask");
        Check(api.clSetKernelArg(api.kernel, 2, sizeof(highlights), &highlights), "arg highlights");
        const float args[] = {low, range, gain, r, g, b};
        for (cl_uint i = 0; i < 6; ++i) Check(api.clSetKernelArg(api.kernel, i+3, sizeof(float), &args[i]), "arg scalar");
        Check(api.clSetKernelArg(api.kernel, 9, sizeof(write_mask), &write_mask), "arg write mask");
        const size_t global = pixels.size();
        Check(api.clEnqueueNDRangeKernel(api.queue, api.kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "extract kernel");
        cl_kernel convolution = cat_eye == 0 ? api.bokeh_kernel : api.cat_eye_kernel;
        Check(api.clSetKernelArg(convolution, 0, sizeof(highlights), &highlights), "arg highlights");
        Check(api.clSetKernelArg(convolution, 1, sizeof(weights), &weights), "arg psf");
        Check(api.clSetKernelArg(convolution, 2, sizeof(result), &result), "arg output");
        const int shape[] = {width, height, psf.half_size};
        for (cl_uint i = 0; i < 3; ++i) Check(api.clSetKernelArg(convolution, i+3, sizeof(int), &shape[i]), "arg shape");
        Check(api.clEnqueueNDRangeKernel(api.queue, convolution, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "bokeh kernel");
        start = std::chrono::steady_clock::now();
        Check(api.clEnqueueReadBuffer(api.queue, result, CL_TRUE, 0, rgb_bytes, output.data(), 0, nullptr, nullptr), "read bokeh");
        end = std::chrono::steady_clock::now();
        if (stats) { stats->downloaded_bytes = rgb_bytes; stats->download_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
    } catch (...) {
        if (result) api.clReleaseMemObject(result);
        if (weights) api.clReleaseMemObject(weights);
        if (highlights) api.clReleaseMemObject(highlights);
        if (input) api.clReleaseMemObject(input);
        throw;
    }
    api.clReleaseMemObject(result);
    api.clReleaseMemObject(weights);
    api.clReleaseMemObject(highlights);
    api.clReleaseMemObject(input);
    std::vector<Vec3> image;
    image.reserve(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i)
        image.push_back({output[3*i], output[3*i+1], output[3*i+2]});
    return image;
}

std::vector<float> OpenClBackend::CircleOfConfusion(const std::vector<float>& depth,
    const Camera& camera, TransferStats* stats) {
    if (stats) *stats = {};
    Defocus validated(camera);
    if (depth.empty()) throw std::invalid_argument("Empty depth map");
    const bool infinite_focus = std::isinf(camera.focus_distance_m);
    const double focal_m = camera.focal_length_mm / 1000.0;
    const double focal_z = focal_m / camera.meters_per_unit;
    const double pupil = (camera.focal_length_mm / camera.f_stop) *
        (0.5 * camera.frame_width_px / camera.sensor_width_mm);
    const float args[] = {
        static_cast<float>(focal_z),
        static_cast<float>(camera.focus_distance_m / camera.meters_per_unit),
        infinite_focus ? 0.0f : static_cast<float>(pupil * focal_m /
            (camera.focus_distance_m - focal_m)),
        static_cast<float>(pupil * focal_z), camera.max_radius_px
    };
    const int infinite_flag = infinite_focus ? 1 : 0;
    const size_t bytes = depth.size() * sizeof(float);
    std::vector<float> output(depth.size());
    auto& api = *impl_;
    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    cl_int error = 0;
    cl_mem input = nullptr, result = nullptr;
    try {
        input = api.clCreateBuffer(api.context, CL_MEM_READ_ONLY, bytes, nullptr, &error);
        Check(error, "clCreateBuffer(depth)");
        result = api.clCreateBuffer(api.context, CL_MEM_WRITE_ONLY, bytes, nullptr, &error);
        Check(error, "clCreateBuffer(coc)");
        auto start = std::chrono::steady_clock::now();
        Check(api.clEnqueueWriteBuffer(api.queue, input, CL_TRUE, 0, bytes, depth.data(), 0, nullptr, nullptr), "upload depth");
        auto end = std::chrono::steady_clock::now();
        if (stats) { stats->uploaded_bytes = bytes;
            stats->upload_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
        Check(api.clSetKernelArg(api.coc_kernel, 0, sizeof(input), &input), "arg depth");
        Check(api.clSetKernelArg(api.coc_kernel, 1, sizeof(result), &result), "arg coc");
        for (cl_uint i = 0; i < 5; ++i)
            Check(api.clSetKernelArg(api.coc_kernel, i+2, sizeof(float), &args[i]), "arg camera");
        Check(api.clSetKernelArg(api.coc_kernel, 7, sizeof(int), &infinite_flag), "arg focus mode");
        const size_t global = depth.size();
        Check(api.clEnqueueNDRangeKernel(api.queue, api.coc_kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "coc kernel");
        start = std::chrono::steady_clock::now();
        Check(api.clEnqueueReadBuffer(api.queue, result, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr), "download coc");
        end = std::chrono::steady_clock::now();
        if (stats) { stats->downloaded_bytes = bytes;
            stats->download_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
    } catch (...) {
        if (result) api.clReleaseMemObject(result);
        if (input) api.clReleaseMemObject(input);
        throw;
    }
    api.clReleaseMemObject(result);
    api.clReleaseMemObject(input);
    return output;
}

DepthBokehLayers OpenClBackend::RenderDepthBokeh(const std::vector<Vec3>& pixels,
    const std::vector<float>& coc, int width, int height,
    const DepthBokehSettings& settings, TransferStats* stats,
    const std::vector<float>* depth, const Camera* camera) {
    if (stats) *stats = {};
    if (width <= 0 || height <= 0 || static_cast<size_t>(width) * height != pixels.size() ||
        coc.size() != pixels.size()) throw std::invalid_argument("Invalid image or guide dimensions");
    if ((depth == nullptr) != (camera == nullptr) || (depth && depth->size() != pixels.size()))
        throw std::invalid_argument("Invalid depth occlusion inputs");
    if (camera) { Defocus validated(*camera); }
    if (depth && (!std::isfinite(settings.depth_tolerance_m) || settings.depth_tolerance_m < 0 ||
        !std::isfinite(settings.depth_tolerance_m / camera->meters_per_unit)))
        throw std::invalid_argument("Invalid depth tolerance");
    const float range = settings.high - settings.low;
    if (!std::isfinite(settings.low) || !std::isfinite(settings.high) ||
        !std::isfinite(range) || range <= 0 || !std::isfinite(settings.gain) ||
        settings.gain < 0 || (settings.color_space != LinearRgbSpace::ACEScg &&
        settings.color_space != LinearRgbSpace::Rec709))
        throw std::invalid_argument("Invalid highlight parameters");
    for (const Vec3& p : pixels)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("Expected finite RGB");
    if (!std::isfinite(settings.aperture.radius) || settings.aperture.radius < 0 ||
        settings.aperture.radius > 16)
        throw std::invalid_argument("Invalid aperture radius");
    const int half = static_cast<int>(std::ceil(settings.aperture.radius));
    std::vector<int> offsets;
    std::vector<float> bank_weights;
    int grid = 1;
    for (int radius = 0; radius <= half; ++radius) {
        Aperture aperture = settings.aperture;
        aperture.radius = static_cast<float>(radius);
        const CatEyeBank bank = BuildCatEyeBank(aperture, settings.cat_eye);
        grid = bank.grid_size;
        offsets.push_back(static_cast<int>(bank_weights.size()));
        for (const Psf& psf : bank.psfs)
            bank_weights.insert(bank_weights.end(), psf.weights.begin(), psf.weights.end());
    }
    std::vector<float> source, near_data(pixels.size() * 3), far_data(pixels.size() * 3);
    source.reserve(pixels.size() * 3);
    for (const Vec3& p : pixels) { source.push_back(p.x); source.push_back(p.y); source.push_back(p.z); }
    const size_t rgb_bytes = source.size() * sizeof(float);
    const size_t coc_bytes = coc.size() * sizeof(float);
    const size_t bank_bytes = bank_weights.size() * sizeof(float);
    const size_t offsets_bytes = offsets.size() * sizeof(int);
    auto& api = *impl_;
    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    cl_int error = 0;
    cl_mem input = nullptr, guide = nullptr, weights = nullptr, positions = nullptr, z_buffer = nullptr;
    cl_mem highlights = nullptr, near_buffer = nullptr, far_buffer = nullptr;
    try {
        auto create = [&](cl_mem& buffer, cl_mem_flags flags, size_t bytes) {
            buffer = api.clCreateBuffer(api.context, flags, bytes, nullptr, &error);
            Check(error, "clCreateBuffer(depth)");
        };
        create(input, CL_MEM_READ_ONLY, rgb_bytes);
        create(guide, CL_MEM_READ_ONLY, coc_bytes);
        if (depth) create(z_buffer, CL_MEM_READ_ONLY, coc_bytes);
        create(weights, CL_MEM_READ_ONLY, bank_bytes);
        create(positions, CL_MEM_READ_ONLY, offsets_bytes);
        create(highlights, CL_MEM_READ_WRITE, rgb_bytes);
        create(near_buffer, CL_MEM_WRITE_ONLY, rgb_bytes);
        create(far_buffer, CL_MEM_WRITE_ONLY, rgb_bytes);
        auto start = std::chrono::steady_clock::now();
        Check(api.clEnqueueWriteBuffer(api.queue, input, CL_TRUE, 0, rgb_bytes, source.data(), 0, nullptr, nullptr), "upload rgb");
        Check(api.clEnqueueWriteBuffer(api.queue, guide, CL_TRUE, 0, coc_bytes, coc.data(), 0, nullptr, nullptr), "upload coc");
        if (depth) Check(api.clEnqueueWriteBuffer(api.queue, z_buffer, CL_TRUE, 0, coc_bytes, depth->data(), 0, nullptr, nullptr), "upload z");
        Check(api.clEnqueueWriteBuffer(api.queue, weights, CL_TRUE, 0, bank_bytes, bank_weights.data(), 0, nullptr, nullptr), "upload psf");
        Check(api.clEnqueueWriteBuffer(api.queue, positions, CL_TRUE, 0, offsets_bytes, offsets.data(), 0, nullptr, nullptr), "upload offsets");
        auto end = std::chrono::steady_clock::now();
        if (stats) { stats->uploaded_bytes = rgb_bytes + coc_bytes + bank_bytes + offsets_bytes + (depth ? coc_bytes : 0);
            stats->upload_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
        const float r = settings.color_space == LinearRgbSpace::ACEScg ? 0.2722287168f : 0.2126f;
        const float g = settings.color_space == LinearRgbSpace::ACEScg ? 0.6740817658f : 0.7152f;
        const float b = settings.color_space == LinearRgbSpace::ACEScg ? 0.0536895174f : 0.0722f;
        const float args[] = {settings.low, range, settings.gain, r, g, b};
        const cl_int write_mask = 0;
        Check(api.clSetKernelArg(api.kernel, 0, sizeof(input), &input), "arg source");
        Check(api.clSetKernelArg(api.kernel, 1, sizeof(near_buffer), &near_buffer), "arg unused mask");
        Check(api.clSetKernelArg(api.kernel, 2, sizeof(highlights), &highlights), "arg highlights");
        for (cl_uint i = 0; i < 6; ++i) Check(api.clSetKernelArg(api.kernel, i+3, sizeof(float), &args[i]), "arg scalar");
        Check(api.clSetKernelArg(api.kernel, 9, sizeof(write_mask), &write_mask), "arg write mask");
        const size_t global = pixels.size();
        Check(api.clEnqueueNDRangeKernel(api.queue, api.kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "extract kernel");
        const cl_mem buffers[] = {highlights, guide, weights, positions, near_buffer, far_buffer};
        for (cl_uint i = 0; i < 6; ++i) Check(api.clSetKernelArg(api.depth_kernel, i, sizeof(cl_mem), &buffers[i]), "arg depth buffer");
        const int shape[] = {width, height, half, grid};
        for (cl_uint i = 0; i < 4; ++i) Check(api.clSetKernelArg(api.depth_kernel, i+6, sizeof(int), &shape[i]), "arg depth shape");
        Check(api.clSetKernelArg(api.depth_kernel, 10, sizeof(float), &settings.aperture.radius), "arg radius limit");
        const cl_mem z_arg = depth ? z_buffer : guide;
        const int use_occlusion = depth ? 1 : 0;
        const float focal_z = depth ? static_cast<float>(camera->focal_length_mm / 1000 / camera->meters_per_unit) : 0;
        const float tolerance = depth ? settings.depth_tolerance_m / static_cast<float>(camera->meters_per_unit) : 0;
        Check(api.clSetKernelArg(api.depth_kernel, 11, sizeof(z_arg), &z_arg), "arg z");
        Check(api.clSetKernelArg(api.depth_kernel, 12, sizeof(use_occlusion), &use_occlusion), "arg occlusion");
        Check(api.clSetKernelArg(api.depth_kernel, 13, sizeof(focal_z), &focal_z), "arg focal z");
        Check(api.clSetKernelArg(api.depth_kernel, 14, sizeof(tolerance), &tolerance), "arg tolerance");
        Check(api.clEnqueueNDRangeKernel(api.queue, api.depth_kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "depth kernel");
        start = std::chrono::steady_clock::now();
        Check(api.clEnqueueReadBuffer(api.queue, near_buffer, CL_TRUE, 0, rgb_bytes, near_data.data(), 0, nullptr, nullptr), "read near");
        Check(api.clEnqueueReadBuffer(api.queue, far_buffer, CL_TRUE, 0, rgb_bytes, far_data.data(), 0, nullptr, nullptr), "read far");
        end = std::chrono::steady_clock::now();
        if (stats) { stats->downloaded_bytes = 2 * rgb_bytes;
            stats->download_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
    } catch (...) {
        for (cl_mem buffer : {far_buffer, near_buffer, highlights, positions, weights, z_buffer, guide, input})
            if (buffer) api.clReleaseMemObject(buffer);
        throw;
    }
    for (cl_mem buffer : {far_buffer, near_buffer, highlights, positions, weights, z_buffer, guide, input})
        api.clReleaseMemObject(buffer);
    DepthBokehLayers layers;
    layers.near.reserve(pixels.size()); layers.far.reserve(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i) {
        layers.near.push_back({near_data[3*i], near_data[3*i+1], near_data[3*i+2]});
        layers.far.push_back({far_data[3*i], far_data[3*i+1], far_data[3*i+2]});
    }
    return layers;
}

std::vector<Vec3> OpenClBackend::ApplyChromatic(const std::vector<Vec3>& pixels,
    int width, int height, const ChromaticAberration& model, TransferStats* stats) {
    if (stats) *stats = {};
    if (width <= 0 || height <= 0 || static_cast<size_t>(width) * height != pixels.size())
        throw std::invalid_argument("Invalid RGB image dimensions");
    const Vec2 center = model.center ? *model.center :
        Vec2{(width - 1) * 0.5f, (height - 1) * 0.5f};
    if (!std::isfinite(center.x) || !std::isfinite(center.y))
        throw std::invalid_argument("Invalid center");
    std::array<cl_int, 4> offsets{}, radii{};
    std::array<float, 4> inverse_scales{};
    std::vector<float> psf_weights;
    for (int channel = 0; channel < 3; ++channel) {
        const float scale = model.scales_rgb[channel];
        if (!std::isfinite(scale) || scale <= 0 || !std::isfinite(1.0f / scale))
            throw std::invalid_argument("Invalid RGB scale");
        const Psf psf = RasterizePsf({model.radii_rgb[channel], 0, 0, 0});
        offsets[channel] = static_cast<cl_int>(psf_weights.size());
        radii[channel] = psf.half_size;
        inverse_scales[channel] = 1.0f / scale;
        psf_weights.insert(psf_weights.end(), psf.weights.begin(), psf.weights.end());
    }
    if (pixels.size() > std::numeric_limits<size_t>::max() / (3 * sizeof(float)))
        throw std::overflow_error("Image too large");
    std::vector<float> source;
    source.reserve(pixels.size() * 3);
    for (const Vec3& p : pixels) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("Expected finite RGB");
        source.insert(source.end(), {p.x, p.y, p.z});
    }
    std::vector<float> output(source.size());
    const size_t rgb_bytes = source.size() * sizeof(float);
    const size_t psf_bytes = psf_weights.size() * sizeof(float);
    auto& api = *impl_;
    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    cl_mem input = nullptr, weights = nullptr, blurred = nullptr, result = nullptr;
    cl_int error = 0;
    try {
        input = api.clCreateBuffer(api.context, CL_MEM_READ_ONLY, rgb_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(input)");
        weights = api.clCreateBuffer(api.context, CL_MEM_READ_ONLY, psf_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(psf)");
        blurred = api.clCreateBuffer(api.context, CL_MEM_READ_WRITE, rgb_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(blurred)");
        result = api.clCreateBuffer(api.context, CL_MEM_WRITE_ONLY, rgb_bytes, nullptr, &error);
        Check(error, "clCreateBuffer(output)");
        auto start = std::chrono::steady_clock::now();
        Check(api.clEnqueueWriteBuffer(api.queue, input, CL_TRUE, 0, rgb_bytes, source.data(), 0, nullptr, nullptr), "upload rgb");
        Check(api.clEnqueueWriteBuffer(api.queue, weights, CL_TRUE, 0, psf_bytes, psf_weights.data(), 0, nullptr, nullptr), "upload psf");
        auto end = std::chrono::steady_clock::now();
        if (stats) { stats->uploaded_bytes = rgb_bytes + psf_bytes; stats->upload_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
        const size_t global = pixels.size();
        Check(api.clSetKernelArg(api.chromatic_blur_kernel, 0, sizeof(input), &input), "blur input");
        Check(api.clSetKernelArg(api.chromatic_blur_kernel, 1, sizeof(weights), &weights), "blur psf");
        Check(api.clSetKernelArg(api.chromatic_blur_kernel, 2, sizeof(blurred), &blurred), "blur output");
        Check(api.clSetKernelArg(api.chromatic_blur_kernel, 3, sizeof(width), &width), "blur width");
        Check(api.clSetKernelArg(api.chromatic_blur_kernel, 4, sizeof(height), &height), "blur height");
        Check(api.clSetKernelArg(api.chromatic_blur_kernel, 5, sizeof(offsets), offsets.data()), "blur offsets");
        Check(api.clSetKernelArg(api.chromatic_blur_kernel, 6, sizeof(radii), radii.data()), "blur radii");
        Check(api.clEnqueueNDRangeKernel(api.queue, api.chromatic_blur_kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "chromatic blur");
        Check(api.clSetKernelArg(api.chromatic_scale_kernel, 0, sizeof(blurred), &blurred), "scale input");
        Check(api.clSetKernelArg(api.chromatic_scale_kernel, 1, sizeof(result), &result), "scale output");
        Check(api.clSetKernelArg(api.chromatic_scale_kernel, 2, sizeof(width), &width), "scale width");
        Check(api.clSetKernelArg(api.chromatic_scale_kernel, 3, sizeof(height), &height), "scale height");
        Check(api.clSetKernelArg(api.chromatic_scale_kernel, 4, sizeof(inverse_scales), inverse_scales.data()), "scale factors");
        const std::array<float, 2> center_xy{center.x, center.y};
        Check(api.clSetKernelArg(api.chromatic_scale_kernel, 5, sizeof(center_xy), center_xy.data()), "scale center");
        Check(api.clEnqueueNDRangeKernel(api.queue, api.chromatic_scale_kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "chromatic scale");
        start = std::chrono::steady_clock::now();
        Check(api.clEnqueueReadBuffer(api.queue, result, CL_TRUE, 0, rgb_bytes, output.data(), 0, nullptr, nullptr), "read chromatic");
        end = std::chrono::steady_clock::now();
        if (stats) { stats->downloaded_bytes = rgb_bytes; stats->download_ms = std::chrono::duration<double, std::milli>(end-start).count(); }
    } catch (...) {
        if (result) api.clReleaseMemObject(result);
        if (blurred) api.clReleaseMemObject(blurred);
        if (weights) api.clReleaseMemObject(weights);
        if (input) api.clReleaseMemObject(input);
        throw;
    }
    api.clReleaseMemObject(result);
    api.clReleaseMemObject(blurred);
    api.clReleaseMemObject(weights);
    api.clReleaseMemObject(input);
    std::vector<Vec3> image;
    image.reserve(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i)
        image.push_back({output[3*i], output[3*i+1], output[3*i+2]});
    return image;
}

}  // namespace opticalfx::gpu
