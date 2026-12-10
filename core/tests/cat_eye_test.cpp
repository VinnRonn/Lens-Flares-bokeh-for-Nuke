#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "bokeh/cat_eye.h"
#include "psf_reference.h"

using opticalfx::Aperture;
using opticalfx::BuildCatEyeBank;
using opticalfx::SampleCatEyePsf;

TEST(CatEye, MatchesNumPyFieldReferences) {
    const auto bank = BuildCatEyeBank(Aperture{4.5f, 5, 19, 0.25f}, 0.8f);
    ASSERT_EQ(bank.grid_size, 5);
    ASSERT_EQ(bank.psfs.size(), 25u);
    const struct { int x; int y; const float* reference; } cases[] = {
        {0, 0, kField_corner},
        {4, 4, kField_mid},
        {5, 3, kField_blend},
    };
    for (const auto& test : cases) {
        const auto psf = SampleCatEyePsf(bank, 9, 9, test.x, test.y);
        ASSERT_EQ(psf.weights.size(), 121u);
        for (size_t i = 0; i < psf.weights.size(); ++i) {
            EXPECT_NEAR(psf.weights[i], test.reference[i], 1e-7f);
        }
    }
}

TEST(CatEye, ConservesEnergyAcrossSourcePositions) {
    for (float strength : {0.0f, 0.8f, 1.0f}) {
        const auto bank = BuildCatEyeBank(Aperture{4.5f, 5, 19, 0.25f}, strength);
        EXPECT_EQ(bank.grid_size, strength == 0 ? 1 : 5);
        for (int y = 0; y < 9; ++y) {
            for (int x = 0; x < 11; ++x) {
                const auto psf = SampleCatEyePsf(bank, 11, 9, x, y);
                const double sum = std::accumulate(psf.weights.begin(), psf.weights.end(), 0.0);
                EXPECT_NEAR(sum, 1.0, 1e-6) << x << ", " << y;
                for (float weight : psf.weights) EXPECT_GE(weight, -1e-7f);
            }
        }
    }
    const auto bank = BuildCatEyeBank(Aperture{0}, 1);
    EXPECT_FLOAT_EQ(SampleCatEyePsf(bank, 1, 1, 0, 0).weights[0], 1);
}

TEST(CatEye, RejectsInvalidInputs) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(BuildCatEyeBank(Aperture{4}, -0.1f), std::invalid_argument);
    EXPECT_THROW(BuildCatEyeBank(Aperture{4}, 1.1f), std::invalid_argument);
    EXPECT_THROW(BuildCatEyeBank(Aperture{4}, nan), std::invalid_argument);
    const auto bank = BuildCatEyeBank(Aperture{4}, 0.8f);
    EXPECT_THROW(SampleCatEyePsf(bank, 0, 9, 0, 0), std::invalid_argument);
    EXPECT_THROW(SampleCatEyePsf(bank, 9, 9, 9, 0), std::invalid_argument);
    EXPECT_THROW(SampleCatEyePsf(bank, 9, 9, 0, -1), std::invalid_argument);
}
