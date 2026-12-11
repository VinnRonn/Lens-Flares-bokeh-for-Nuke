#include "lens/lens.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace opticalfx {
namespace {
TEST(Lens, PointAndInverseWarp) {
    LensDistortion lens;
    lens.k1=0.1f; lens.p1=0.01f; lens.anamorphic=1.3f;
    const Vec2 p=DistortPoint({6,3},9,7,lens);
    EXPECT_NEAR(p.x,6.029586f,2e-6f); // RND-010 NumPy reference
    EXPECT_NEAR(p.y,3.005917f,2e-6f);
    std::vector<Vec3> image(63);
    for (int y=0;y<7;++y) for (int x=0;x<9;++x) image[y*9+x]={float(x),float(y),-3.0f};
    auto warped=WarpDistortion(image,9,7,lens,WarpDirection::Distort);
    EXPECT_NEAR(warped[3*9+6].x,5.9717073f,2e-6f);
    EXPECT_NEAR(warped[3*9+6].y,2.9943304f,2e-6f);
    EXPECT_NEAR(warped[3*9+6].z,-3.0f,2e-4f);
    EXPECT_EQ(WarpDistortion(image,9,7,LensDistortion{},WarpDirection::Distort).size(),image.size());
}
TEST(Lens, StmapAndInvalidSamples) {
    const std::vector<Vec3> image{{10,0,0},{20,0,0},{30,0,0},{40,0,0}};
    const float nan=std::numeric_limits<float>::quiet_NaN();
    auto out=WarpStmap(image,2,2,{{0,0},{1,1},{0.5f,0.5f},{nan,0}},2,2);
    EXPECT_FLOAT_EQ(out[0].x,30);
    EXPECT_FLOAT_EQ(out[1].x,20);
    EXPECT_FLOAT_EQ(out[2].x,25);
    EXPECT_FLOAT_EQ(out[3].x,0);
}
TEST(Lens, ChromaticChannelsAndSignedHdr) {
    std::vector<Vec3> image(25);
    image[2*5+2]={10,-4,2};
    ChromaticAberration model;
    model.radii_rgb={{0,1,0}};
    model.scales_rgb={{1,1,2}};
    auto out=ApplyChromatic(image,5,5,model);
    EXPECT_FLOAT_EQ(out[12].x,10);
    EXPECT_LT(out[12].y,0);
    EXPECT_NEAR(out[12].y,-1.2307693f,2e-6f); // RND-011 NumPy reference
    EXPECT_FLOAT_EQ(out[12].z,2);
    EXPECT_NEAR(out[11].y,-0.5769231f,2e-6f);
    EXPECT_FLOAT_EQ(out[11].z,1);
    EXPECT_FLOAT_EQ(out[0].x,0);
    EXPECT_THROW(ApplyChromatic(image,5,5,ChromaticAberration{{0,1,1}}),std::invalid_argument);
}
} // namespace
} // namespace opticalfx
