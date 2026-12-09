#include <algorithm>
#include <cstring>

#include "ofxImageEffect.h"

namespace {
OfxHost* host = nullptr;
OfxImageEffectSuiteV1* effects = nullptr;
OfxPropertySuiteV1* properties = nullptr;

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

OfxStatus describe_context(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    if (effects->clipDefine(effect, kOfxImageEffectOutputClipName, &props) != kOfxStatOK) return kOfxStatFailed;
    properties->propSetString(props, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    if (effects->clipDefine(effect, kOfxImageEffectSimpleSourceClipName, &props) != kOfxStatOK) return kOfxStatFailed;
    properties->propSetString(props, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    return kOfxStatOK;
}

struct Image {
    OfxPropertySetHandle handle = nullptr;
    OfxRectI bounds{};
    int row_bytes = 0;
    char* data = nullptr;

    ~Image() { if (handle) effects->clipReleaseImage(handle); }
    bool fetch(OfxImageEffectHandle effect, const char* name, OfxTime time) {
        OfxImageClipHandle clip = nullptr;
        if (effects->clipGetHandle(effect, name, &clip, nullptr) != kOfxStatOK ||
            effects->clipGetImage(clip, time, nullptr, &handle) != kOfxStatOK) return false;
        void* ptr = nullptr;
        return properties->propGetIntN(handle, kOfxImagePropBounds, 4, &bounds.x1) == kOfxStatOK &&
            properties->propGetInt(handle, kOfxImagePropRowBytes, 0, &row_bytes) == kOfxStatOK &&
            properties->propGetPointer(handle, kOfxImagePropData, 0, &ptr) == kOfxStatOK &&
            (data = static_cast<char*>(ptr)) != nullptr;
    }
    float* pixel(int x, int y) const {
        if (x < bounds.x1 || x >= bounds.x2 || y < bounds.y1 || y >= bounds.y2) return nullptr;
        return reinterpret_cast<float*>(data + (y - bounds.y1) * row_bytes +
                                        (x - bounds.x1) * 4 * sizeof(float));
    }
};

OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle args) {
    OfxTime time = 0;
    OfxRectI window{};
    if (properties->propGetDouble(args, kOfxPropTime, 0, &time) != kOfxStatOK ||
        properties->propGetIntN(args, kOfxImageEffectPropRenderWindow, 4, &window.x1) != kOfxStatOK)
        return kOfxStatFailed;
    Image source, output;
    if (!output.fetch(effect, kOfxImageEffectOutputClipName, time) ||
        !source.fetch(effect, kOfxImageEffectSimpleSourceClipName, time))
        return kOfxStatFailed;
    for (int y = window.y1; y < window.y2; ++y) {
        if (effects->abort(effect)) return kOfxStatOK;
        for (int x = window.x1; x < window.x2; ++x) {
            float* dst = output.pixel(x, y);
            float* src = source.pixel(x, y);
            if (!dst) continue;
            if (src) std::memcpy(dst, src, 4 * sizeof(float));
            else std::fill_n(dst, 4, 0.0f);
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
