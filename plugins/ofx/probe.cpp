// OpticalFX OFX Probe — Phase 2 acceptance instrumentation.
//
// The probe copies 32-bit float RGBA pixels unchanged, including negative values
// and HDR above 1.0, and measures the three things Phase 2 has to close inside
// NukeX 17.1v2:
//
//   1. which GPU API is reachable from the host process,
//   2. what a CPU to GPU buffer transfer costs,
//   3. whether the host can drive the core through explicit parameters.
//
// The measurements are written to the `probeReport` parameter so they are
// visible in the node, and posted to the host log.
//
// OpenCL is resolved at runtime through the platform loader, so the plugin
// needs no OpenCL SDK at build time and no import library at load time.

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ofxImageEffect.h"
#include "ofxMessage.h"
#include "ofxParam.h"
#include "ofxProperty.h"

#if defined(_WIN32)
#include <windows.h>
#define OFX_PROBE_API __stdcall
#elif defined(__linux__)
#include <dlfcn.h>
#define OFX_PROBE_API
#else
#define OFX_PROBE_API
#endif

namespace {

// ---------------------------------------------------------------------------
// OpenCL entry points, resolved at runtime
// ---------------------------------------------------------------------------

using ClInt = int32_t;
using ClUint = uint32_t;
using ClUlong = uint64_t;
using ClBool = uint32_t;
using ClDeviceType = uint64_t;
using ClDeviceId = void*;
using ClPlatformId = void*;
using ClContext = void*;
using ClCommandQueue = void*;
using ClMem = void*;
using ClMemFlags = ClUlong;
using ClQueueProperties = ClUlong;

constexpr ClInt kClSuccess = 0;
constexpr ClBool kClTrue = 1;
constexpr ClDeviceType kClDeviceTypeGpu = 1 << 2;
constexpr ClUint kClDeviceTypeInfo = 0x1000;
constexpr ClUint kClDeviceVendorInfo = 0x102C;
constexpr ClUint kClDeviceNameInfo = 0x102B;
constexpr ClUint kClDriverVersionInfo = 0x102D;
constexpr ClUint kClDeviceGlobalMemSizeInfo = 0x101F;
constexpr ClUint kClDeviceMaxMemAllocSizeInfo = 0x1010;
constexpr ClMemFlags kClMemReadWrite = 1 << 0;
constexpr ClInt kClPlatformNotFound = -1001;
constexpr ClInt kClDeviceNotFound = -1;

struct OpenClApi {
    ClInt(OFX_PROBE_API* GetPlatformIDs)(ClUint, ClPlatformId*, ClUint*) = nullptr;
    ClInt(OFX_PROBE_API* GetDeviceIDs)(ClPlatformId, ClDeviceType, ClUint, ClDeviceId*, ClUint*) = nullptr;
    ClInt(OFX_PROBE_API* GetDeviceInfo)(ClDeviceId, ClUint, size_t, void*, size_t*) = nullptr;
    ClContext(OFX_PROBE_API* CreateContext)(const void*, ClUint, const ClDeviceId*, void*, void*, ClInt*) = nullptr;
    ClCommandQueue(OFX_PROBE_API* CreateCommandQueue)(ClContext, ClDeviceId, ClQueueProperties, ClInt*) = nullptr;
    ClMem(OFX_PROBE_API* CreateBuffer)(ClContext, ClMemFlags, size_t, void*, ClInt*) = nullptr;
    ClInt(OFX_PROBE_API* EnqueueWriteBuffer)(ClCommandQueue, ClMem, ClBool, size_t, size_t, const void*,
                                             ClUint, const void*, void*) = nullptr;
    ClInt(OFX_PROBE_API* EnqueueReadBuffer)(ClCommandQueue, ClMem, ClBool, size_t, size_t, void*,
                                            ClUint, const void*, void*) = nullptr;
    ClInt(OFX_PROBE_API* Finish)(ClCommandQueue) = nullptr;
    ClInt(OFX_PROBE_API* ReleaseMemObject)(ClMem) = nullptr;
    ClInt(OFX_PROBE_API* ReleaseCommandQueue)(ClCommandQueue) = nullptr;
    ClInt(OFX_PROBE_API* ReleaseContext)(ClContext) = nullptr;
};

struct GpuReport {
    bool loader_found = false;
    bool context_created = false;
    bool buffer_created = false;
    ClUint platform_count = 0;
    ClUint device_count = 0;
    std::string device_name;
    std::string vendor;
    std::string driver_version;
    unsigned long long global_mem_mb = 0;
    unsigned long long max_alloc_mb = 0;
    size_t buffer_bytes = 0;
    double write_ms = 0.0;
    double read_ms = 0.0;
    double round_trip_gb_per_s = 0.0;
    std::string failure;
    int error_code = 0;
};

#if !defined(_WIN32) && !defined(__linux__)
constexpr const char* kOpenClLibrary = "OpenCL";
#endif

#if defined(_WIN32) || defined(__linux__)
#if defined(_WIN32)
using ModuleHandle = HMODULE;
constexpr const char* kOpenClLibrary = "OpenCL.dll";
#else
using ModuleHandle = void*;
constexpr const char* kOpenClLibrary = "libOpenCL.so.1";
#endif

ModuleHandle open_opencl() {
#if defined(_WIN32)
    return LoadLibraryA(kOpenClLibrary);
#else
    return dlopen(kOpenClLibrary, RTLD_NOW | RTLD_LOCAL);
#endif
}

struct OpenClModule {
    ModuleHandle handle = open_opencl();

    ~OpenClModule() {
        if (handle == nullptr) return;
#if defined(_WIN32)
        FreeLibrary(handle);
#else
        dlclose(handle);
#endif
    }
};

template <typename Fn>
Fn resolve(ModuleHandle module, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(module, name)));
#else
    return reinterpret_cast<Fn>(dlsym(module, name));
#endif
}
#endif

std::string device_info_string(const OpenClApi& api, ClDeviceId device, ClUint parameter) {
    size_t size = 0;
    if (api.GetDeviceInfo(device, parameter, 0, nullptr, &size) != kClSuccess || size == 0) {
        return std::string();
    }
    std::vector<char> buffer(size);
    if (api.GetDeviceInfo(device, parameter, size, buffer.data(), nullptr) != kClSuccess) {
        return std::string();
    }
    return std::string(buffer.data());
}

GpuReport probe_gpu(size_t requested_bytes) {
    GpuReport report;

#if defined(_WIN32) || defined(__linux__)
    OpenClModule module;
    if (module.handle == nullptr) {
        report.failure = std::string(kOpenClLibrary) + " was not found in the host process";
        return report;
    }
    report.loader_found = true;

    OpenClApi api;
    api.GetPlatformIDs = resolve<decltype(api.GetPlatformIDs)>(module.handle, "clGetPlatformIDs");
    api.GetDeviceIDs = resolve<decltype(api.GetDeviceIDs)>(module.handle, "clGetDeviceIDs");
    api.GetDeviceInfo = resolve<decltype(api.GetDeviceInfo)>(module.handle, "clGetDeviceInfo");
    api.CreateContext = resolve<decltype(api.CreateContext)>(module.handle, "clCreateContext");
    api.CreateCommandQueue = resolve<decltype(api.CreateCommandQueue)>(module.handle, "clCreateCommandQueue");
    api.CreateBuffer = resolve<decltype(api.CreateBuffer)>(module.handle, "clCreateBuffer");
    api.EnqueueWriteBuffer = resolve<decltype(api.EnqueueWriteBuffer)>(module.handle, "clEnqueueWriteBuffer");
    api.EnqueueReadBuffer = resolve<decltype(api.EnqueueReadBuffer)>(module.handle, "clEnqueueReadBuffer");
    api.Finish = resolve<decltype(api.Finish)>(module.handle, "clFinish");
    api.ReleaseMemObject = resolve<decltype(api.ReleaseMemObject)>(module.handle, "clReleaseMemObject");
    api.ReleaseCommandQueue = resolve<decltype(api.ReleaseCommandQueue)>(module.handle, "clReleaseCommandQueue");
    api.ReleaseContext = resolve<decltype(api.ReleaseContext)>(module.handle, "clReleaseContext");

    if (api.GetPlatformIDs == nullptr || api.GetDeviceIDs == nullptr || api.GetDeviceInfo == nullptr) {
        report.failure = std::string(kOpenClLibrary) + " does not expose the required entry points";
        return report;
    }

    ClUint platform_count = 0;
    ClInt status = api.GetPlatformIDs(0, nullptr, &platform_count);
    if (status == kClPlatformNotFound || (status == kClSuccess && platform_count == 0)) {
        report.failure = "no OpenCL platform is registered in the host process";
        report.error_code = status;
        return report;
    }
    if (status != kClSuccess) {
        report.failure = "clGetPlatformIDs failed";
        report.error_code = status;
        return report;
    }
    report.platform_count = platform_count;

    std::vector<ClPlatformId> platforms(platform_count);
    if (api.GetPlatformIDs(platform_count, platforms.data(), nullptr) != kClSuccess) {
        report.failure = "clGetPlatformIDs failed while listing platforms";
        return report;
    }

    ClDeviceId device = nullptr;
    ClUint device_count = 0;
    for (ClPlatformId platform : platforms) {
        ClUint found = 0;
        ClInt device_status = api.GetDeviceIDs(platform, kClDeviceTypeGpu, 1, &device, &found);
        if (device_status == kClSuccess && found > 0 && device != nullptr) {
            device_count = found;
            break;
        }
        device = nullptr;
    }
    report.device_count = device_count;
    if (device == nullptr) {
        report.failure = "no OpenCL GPU device is available to the host process";
        return report;
    }

    report.device_name = device_info_string(api, device, kClDeviceNameInfo);
    report.vendor = device_info_string(api, device, kClDeviceVendorInfo);
    report.driver_version = device_info_string(api, device, kClDriverVersionInfo);

    ClUlong global_mem = 0;
    if (api.GetDeviceInfo(device, kClDeviceGlobalMemSizeInfo, sizeof(global_mem), &global_mem, nullptr) == kClSuccess) {
        report.global_mem_mb = global_mem / (1024ull * 1024ull);
    }
    ClUlong max_alloc = 0;
    if (api.GetDeviceInfo(device, kClDeviceMaxMemAllocSizeInfo, sizeof(max_alloc), &max_alloc, nullptr) == kClSuccess) {
        report.max_alloc_mb = max_alloc / (1024ull * 1024ull);
    }

    if (api.CreateContext == nullptr || api.CreateCommandQueue == nullptr || api.CreateBuffer == nullptr ||
        api.EnqueueWriteBuffer == nullptr || api.EnqueueReadBuffer == nullptr ||
        api.ReleaseMemObject == nullptr || api.ReleaseCommandQueue == nullptr || api.ReleaseContext == nullptr) {
        report.failure = std::string(kOpenClLibrary) + " does not expose context and buffer entry points";
        return report;
    }

    ClInt error = kClSuccess;
    ClContext context = api.CreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
    if (context == nullptr || error != kClSuccess) {
        report.failure = "clCreateContext failed";
        report.error_code = error;
        return report;
    }
    report.context_created = true;

    ClCommandQueue queue = api.CreateCommandQueue(context, device, 0, &error);
    if (queue == nullptr || error != kClSuccess) {
        api.ReleaseContext(context);
        report.failure = "clCreateCommandQueue failed";
        report.error_code = error;
        return report;
    }

    size_t bytes = requested_bytes;
    if (bytes < 4ull * 1024ull * 1024ull) bytes = 4ull * 1024ull * 1024ull;
    if (bytes > 64ull * 1024ull * 1024ull) bytes = 64ull * 1024ull * 1024ull;
    report.buffer_bytes = bytes;

    ClMem buffer = api.CreateBuffer(context, kClMemReadWrite, bytes, nullptr, &error);
    if (buffer == nullptr || error != kClSuccess) {
        api.ReleaseCommandQueue(queue);
        api.ReleaseContext(context);
        report.failure = "clCreateBuffer failed";
        report.error_code = error;
        return report;
    }
    report.buffer_created = true;

    std::vector<char> host(bytes, 0);
    const auto write_start = std::chrono::steady_clock::now();
    status = api.EnqueueWriteBuffer(queue, buffer, kClTrue, 0, bytes, host.data(), 0, nullptr, nullptr);
    if (status != kClSuccess) {
        api.ReleaseMemObject(buffer);
        api.ReleaseCommandQueue(queue);
        api.ReleaseContext(context);
        report.failure = "clEnqueueWriteBuffer failed";
        report.error_code = status;
        return report;
    }
    const auto write_end = std::chrono::steady_clock::now();

    const auto read_start = std::chrono::steady_clock::now();
    status = api.EnqueueReadBuffer(queue, buffer, kClTrue, 0, bytes, host.data(), 0, nullptr, nullptr);
    if (status != kClSuccess) {
        api.ReleaseMemObject(buffer);
        api.ReleaseCommandQueue(queue);
        api.ReleaseContext(context);
        report.failure = "clEnqueueReadBuffer failed";
        report.error_code = status;
        return report;
    }
    const auto read_end = std::chrono::steady_clock::now();

    if (api.Finish != nullptr) {
        api.Finish(queue);
    }
    api.ReleaseMemObject(buffer);
    api.ReleaseCommandQueue(queue);
    api.ReleaseContext(context);

    report.write_ms = std::chrono::duration<double, std::milli>(write_end - write_start).count();
    report.read_ms = std::chrono::duration<double, std::milli>(read_end - read_start).count();
    const double total_seconds = (report.write_ms + report.read_ms) / 1000.0;
    if (total_seconds > 0.0) {
        report.round_trip_gb_per_s = (2.0 * static_cast<double>(bytes)) / total_seconds / 1.0e9;
    }
#else
    report.failure = "the GPU probe is implemented for Windows hosts";
#endif

    return report;
}

// ---------------------------------------------------------------------------
// Plugin state
// ---------------------------------------------------------------------------

OfxHost* host = nullptr;
OfxImageEffectSuiteV1* effects = nullptr;
OfxPropertySuiteV1* properties = nullptr;
OfxParameterSuiteV1* parameters = nullptr;
OfxMessageSuiteV1* messages = nullptr;

std::string format_line(const char* format, ...) {
    char buffer[2048];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(buffer, sizeof(buffer), format, arguments);
    va_end(arguments);
    return std::string(buffer);
}

void log_line(OfxImageEffectHandle effect, const char* text) {
    if (messages != nullptr) {
        messages->message(effect, kOfxMessageLog, "OpticalFXProbe", "%s", text);
    }
}

OfxStatus describe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    if (effects->getPropertySet(effect, &props) != kOfxStatOK) return kOfxStatFailed;
    properties->propSetString(props, kOfxPropLabel, 0, "OpticalFX Probe");
    properties->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, "OpticalFX");
    properties->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    properties->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    properties->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 1);
    return kOfxStatOK;
}

void define_double_parameter(OfxParamSetHandle param_set, const char* name, const char* label,
                             const char* hint, double default_value, double minimum, double maximum) {
    OfxPropertySetHandle props = nullptr;
    if (parameters->paramDefine(param_set, kOfxParamTypeDouble, name, &props) != kOfxStatOK) return;
    properties->propSetString(props, kOfxPropLabel, 0, label);
    properties->propSetString(props, kOfxParamPropHint, 0, hint);
    properties->propSetDouble(props, kOfxParamPropDefault, 0, default_value);
    properties->propSetDouble(props, kOfxParamPropMin, 0, minimum);
    properties->propSetDouble(props, kOfxParamPropMax, 0, maximum);
}

void define_string_parameter(OfxParamSetHandle param_set, const char* name, const char* label,
                             const char* hint, const char* default_value, bool multiline) {
    OfxPropertySetHandle props = nullptr;
    if (parameters->paramDefine(param_set, kOfxParamTypeString, name, &props) != kOfxStatOK) return;
    properties->propSetString(props, kOfxPropLabel, 0, label);
    properties->propSetString(props, kOfxParamPropHint, 0, hint);
    properties->propSetString(props, kOfxParamPropDefault, 0, default_value);
    properties->propSetString(props, kOfxParamPropStringMode, 0,
                              multiline ? kOfxParamStringIsMultiLine : kOfxParamStringIsSingleLine);
}

OfxStatus describe_context(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    if (effects->clipDefine(effect, kOfxImageEffectOutputClipName, &props) != kOfxStatOK) return kOfxStatFailed;
    properties->propSetString(props, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    if (effects->clipDefine(effect, kOfxImageEffectSimpleSourceClipName, &props) != kOfxStatOK) return kOfxStatFailed;
    properties->propSetString(props, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);

    if (parameters == nullptr) return kOfxStatOK;

    OfxParamSetHandle param_set = nullptr;
    if (effects->getParamSet(effect, &param_set) != kOfxStatOK) return kOfxStatFailed;

    define_double_parameter(param_set, "cameraFov", "Camera FOV (deg)",
                            "Field of view of the host 3D camera; filled by the Nuke adapter in Phase 4.",
                            50.0, 1.0, 180.0);
    define_double_parameter(param_set, "cameraFocusDistance", "Camera focus distance (m)",
                            "Focus distance of the host 3D camera; filled by the Nuke adapter in Phase 4.",
                            3.0, 0.0, 100000.0);
    define_string_parameter(param_set, "cameraSource", "Camera source",
                            "Identifier of the host 3D camera; filled by the Nuke adapter in Phase 4.", "", false);
    define_string_parameter(param_set, "probeReport", "Probe report",
                            "Diagnostics measured by the probe: host API, OpenCL device, CPU to GPU transfer cost.",
                            "", true);
    return kOfxStatOK;
}

struct Image {
    OfxPropertySetHandle handle = nullptr;
    OfxRectI bounds{};
    int row_bytes = 0;
    char* data = nullptr;

    ~Image() {
        if (handle != nullptr) {
            effects->clipReleaseImage(handle);
        }
    }

    bool fetch(OfxImageEffectHandle effect, const char* name, OfxTime time) {
        OfxImageClipHandle clip = nullptr;
        if (effects->clipGetHandle(effect, name, &clip, nullptr) != kOfxStatOK ||
            effects->clipGetImage(clip, time, nullptr, &handle) != kOfxStatOK) {
            return false;
        }
        void* pointer = nullptr;
        return properties->propGetIntN(handle, kOfxImagePropBounds, 4, &bounds.x1) == kOfxStatOK &&
               properties->propGetInt(handle, kOfxImagePropRowBytes, 0, &row_bytes) == kOfxStatOK &&
               properties->propGetPointer(handle, kOfxImagePropData, 0, &pointer) == kOfxStatOK &&
               (data = static_cast<char*>(pointer)) != nullptr;
    }

    float* pixel(int x, int y) const {
        if (x < bounds.x1 || x >= bounds.x2 || y < bounds.y1 || y >= bounds.y2) return nullptr;
        return reinterpret_cast<float*>(data + static_cast<ptrdiff_t>(y - bounds.y1) * row_bytes +
                                        static_cast<ptrdiff_t>(x - bounds.x1) * 4 * sizeof(float));
    }
};

double read_double_parameter(OfxParamSetHandle param_set, const char* name, double fallback) {
    if (parameters == nullptr || param_set == nullptr) return fallback;
    OfxParamHandle handle = nullptr;
    if (parameters->paramGetHandle(param_set, name, &handle, nullptr) != kOfxStatOK || handle == nullptr) {
        return fallback;
    }
    double value = fallback;
    if (parameters->paramGetValue(handle, &value) != kOfxStatOK) return fallback;
    return value;
}

std::string read_string_parameter(OfxParamSetHandle param_set, const char* name) {
    if (parameters == nullptr || param_set == nullptr) return std::string();
    OfxParamHandle handle = nullptr;
    if (parameters->paramGetHandle(param_set, name, &handle, nullptr) != kOfxStatOK || handle == nullptr) {
        return std::string();
    }
    char* value = nullptr;
    if (parameters->paramGetValue(handle, &value) != kOfxStatOK || value == nullptr) return std::string();
    return std::string(value);
}

std::string build_report(OfxImageEffectHandle effect, const OfxRectI& window, const Image& output,
                          const Image& source, const GpuReport& gpu, OfxParamSetHandle param_set) {
    std::string report;
    report += "OpticalFX Probe report\n";

    int host_api_version = 0;
    OfxPropertySetHandle effect_props = nullptr;
    if (effects->getPropertySet(effect, &effect_props) == kOfxStatOK) {
        properties->propGetInt(effect_props, kOfxPropAPIVersion, 0, &host_api_version);
    }
    report += format_line("host OFX API: %d\n", host_api_version);

    const long long window_pixels =
        static_cast<long long>(window.x2 - window.x1) * static_cast<long long>(window.y2 - window.y1);
    report += format_line("window: %d x %d px (%lld px), row bytes %d\n", window.x2 - window.x1,
                           window.y2 - window.y1, window_pixels, output.row_bytes);
    report += format_line("output bounds: %d,%d - %d,%d | source bounds: %d,%d - %d,%d\n",
                           output.bounds.x1, output.bounds.y1, output.bounds.x2, output.bounds.y2,
                           source.bounds.x1, source.bounds.y1, source.bounds.x2, source.bounds.y2);

    report += format_line("params: cameraFov=%.3f cameraFocusDistance=%.3f cameraSource=\"%s\"\n",
                           read_double_parameter(param_set, "cameraFov", 0.0),
                           read_double_parameter(param_set, "cameraFocusDistance", 0.0),
                           read_string_parameter(param_set, "cameraSource").c_str());

    if (gpu.loader_found) {
        report += format_line("gpu: %s loaded\n", kOpenClLibrary);
        report += format_line("gpu: platforms=%u devices=%u\n", gpu.platform_count, gpu.device_count);
        report += format_line("gpu: device=%s\n", gpu.device_name.c_str());
        report += format_line("gpu: vendor=%s driver=%s\n", gpu.vendor.c_str(), gpu.driver_version.c_str());
        report += format_line("gpu: vram=%llu MB global, %llu MB max allocation\n", gpu.global_mem_mb,
                               gpu.max_alloc_mb);
        if (gpu.buffer_created) {
            report += format_line("gpu: buffer %.1f MB, write %.3f ms, read %.3f ms, round trip %.2f GB/s\n",
                                   static_cast<double>(gpu.buffer_bytes) / (1024.0 * 1024.0), gpu.write_ms,
                                   gpu.read_ms, gpu.round_trip_gb_per_s);
        }
        if (!gpu.failure.empty()) {
            report += format_line("gpu: FAILED at %s (code %d)\n", gpu.failure.c_str(), gpu.error_code);
        }
    } else {
        report += format_line("gpu: %s\n", gpu.failure.c_str());
    }
    return report;
}

OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle args) {
    OfxTime time = 0;
    OfxRectI window{};
    if (properties->propGetDouble(args, kOfxPropTime, 0, &time) != kOfxStatOK ||
        properties->propGetIntN(args, kOfxImageEffectPropRenderWindow, 4, &window.x1) != kOfxStatOK) {
        return kOfxStatFailed;
    }

    Image source;
    Image output;
    if (!output.fetch(effect, kOfxImageEffectOutputClipName, time) ||
        !source.fetch(effect, kOfxImageEffectSimpleSourceClipName, time)) {
        return kOfxStatFailed;
    }

    for (int y = window.y1; y < window.y2; ++y) {
        if (effects->abort(effect)) return kOfxStatOK;

        const int destination_x1 = std::max(window.x1, output.bounds.x1);
        const int destination_x2 = std::min(window.x2, output.bounds.x2);
        if (destination_x2 <= destination_x1) continue;

        float* destination_row = output.pixel(destination_x1, y);
        if (destination_row == nullptr) continue;
        const int destination_width = destination_x2 - destination_x1;

        const int source_x1 = std::max(window.x1, source.bounds.x1);
        const int source_x2 = std::min(window.x2, source.bounds.x2);
        const float* source_row = source.pixel(source_x1, y);

        if (source_row == nullptr || source_x2 <= source_x1) {
            std::fill_n(destination_row, static_cast<size_t>(destination_width) * 4, 0.0f);
            continue;
        }

        const int copy_width = std::min(destination_width, source_x2 - source_x1);
        std::memcpy(destination_row, source_row, static_cast<size_t>(copy_width) * 4 * sizeof(float));
        if (copy_width < destination_width) {
            std::fill_n(destination_row + static_cast<ptrdiff_t>(copy_width) * 4,
                        static_cast<size_t>(destination_width - copy_width) * 4, 0.0f);
        }
    }

    OfxParamSetHandle param_set = nullptr;
    if (parameters != nullptr) {
        effects->getParamSet(effect, &param_set);
    }

    const size_t frame_bytes = static_cast<size_t>(output.row_bytes) *
                               static_cast<size_t>(std::max(0, output.bounds.y2 - output.bounds.y1));
    const GpuReport gpu = probe_gpu(frame_bytes);
    const std::string report = build_report(effect, window, output, source, gpu, param_set);
    log_line(effect, report.c_str());

    if (parameters != nullptr && param_set != nullptr) {
        OfxParamHandle report_handle = nullptr;
        if (parameters->paramGetHandle(param_set, "probeReport", &report_handle, nullptr) == kOfxStatOK &&
            report_handle != nullptr) {
            parameters->paramSetValue(report_handle, report.c_str());
        }
    }

    return kOfxStatOK;
}

OfxStatus main_entry(const char* action, const void* handle, OfxPropertySetHandle in_args,
                     OfxPropertySetHandle) {
    if (!action) return kOfxStatErrValue;
    if (std::strcmp(action, kOfxActionLoad) == 0) {
        if (!host) return kOfxStatErrMissingHostFeature;
        effects = reinterpret_cast<OfxImageEffectSuiteV1*>(
            const_cast<void*>(host->fetchSuite(host->host, kOfxImageEffectSuite, 1)));
        properties = reinterpret_cast<OfxPropertySuiteV1*>(
            const_cast<void*>(host->fetchSuite(host->host, kOfxPropertySuite, 1)));
        parameters = reinterpret_cast<OfxParameterSuiteV1*>(
            const_cast<void*>(host->fetchSuite(host->host, kOfxParameterSuite, 1)));
        messages = reinterpret_cast<OfxMessageSuiteV1*>(
            const_cast<void*>(host->fetchSuite(host->host, kOfxMessageSuite, 1)));
        return effects && properties ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    }
    if (std::strcmp(action, kOfxActionUnload) == 0) return kOfxStatOK;
    if (!effects || !properties) return kOfxStatErrMissingHostFeature;
    auto effect = reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle));
    if (std::strcmp(action, kOfxActionDescribe) == 0) return describe(effect);
    if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0) return describe_context(effect);
    if (std::strcmp(action, kOfxImageEffectActionRender) == 0) return render(effect, in_args);
    return kOfxStatReplyDefault;
}

void set_host(OfxHost* value) { host = value; }
OfxPlugin plugin = {kOfxImageEffectPluginApi, 1, "com.opticalfx.Probe", 1, 0, set_host, main_entry};
}

OfxExport int OfxGetNumberOfPlugins() { return 1; }
OfxExport OfxPlugin* OfxGetPlugin(int index) { return index == 0 ? &plugin : nullptr; }
