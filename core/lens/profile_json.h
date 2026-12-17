#pragma once

#include "lens/bokeh_profile.h"
#include "lens/ghost_profile.h"

#include <string>

namespace opticalfx {

struct GhostProfileDocument {
    int width = 0, height = 0;
    LinearRgbSpace color_space = LinearRgbSpace::ACEScg;
    std::vector<Ghost> ghosts;
};

std::string SaveGhostProfileJson(const GhostProfileDocument& profile);
GhostProfileDocument LoadGhostProfileJson(const std::string& json);
std::string SaveBokehProfileJson(const BokehProfile& profile);
BokehProfile LoadBokehProfileJson(const std::string& json);

} // namespace opticalfx
