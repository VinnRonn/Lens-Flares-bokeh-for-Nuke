#ifndef OPTICALFX_CORE_GPU_OPENCL_BACKEND_H
#define OPTICALFX_CORE_GPU_OPENCL_BACKEND_H

#include <cstddef>
#include <mutex>
#include <string>
#include <vector>

#include "color/highlights.h"
#include "bokeh/psf.h"
#include "bokeh/depth_bokeh.h"
#include "camera/defocus.h"
#include "lens/lens.h"

namespace opticalfx::gpu {

struct TransferStats {
    std::size_t uploaded_bytes = 0;
    std::size_t downloaded_bytes = 0;
    double upload_ms = 0;
    double download_ms = 0;
};

// Throws std::runtime_error if OpenCL or a GPU is unavailable.
class OpenClBackend {
public:
    OpenClBackend();
    ~OpenClBackend();
    OpenClBackend(const OpenClBackend&) = delete;
    OpenClBackend& operator=(const OpenClBackend&) = delete;

    const std::string& device_name() const { return device_name_; }
    std::vector<HighlightResult> ExtractHighlights(const std::vector<Vec3>& pixels,
        float low, float high, float gain, LinearRgbSpace space, TransferStats* stats = nullptr);
    std::vector<Vec3> RenderBokeh(const std::vector<Vec3>& pixels, int width, int height,
        const Aperture& aperture, float low, float high, float gain,
        LinearRgbSpace space, TransferStats* stats = nullptr, float cat_eye = 0);
    DepthBokehLayers RenderDepthBokeh(const std::vector<Vec3>& pixels,
        const std::vector<float>& coc, int width, int height,
        const DepthBokehSettings& settings, TransferStats* stats = nullptr,
        const std::vector<float>* depth = nullptr, const Camera* camera = nullptr);
    std::vector<float> CircleOfConfusion(const std::vector<float>& depth,
        const Camera& camera, TransferStats* stats = nullptr);
    std::vector<Vec3> ApplyChromatic(const std::vector<Vec3>& pixels, int width, int height,
        const ChromaticAberration& model, TransferStats* stats = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    std::string device_name_;
    std::mutex dispatch_mutex_;
};

}  // namespace opticalfx::gpu
#endif
