#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "bokeh/psf.h"
#include "psf_reference.h"

using opticalfx::Aperture;
using opticalfx::BuildFieldPsfBank;
using opticalfx::RasterizePsf;
using opticalfx::SampleFieldPsf;

TEST(Psf, MatchesNumPyGeometryAndEnergy) {
    for (const auto& reference : kPsfReferences) {
        SCOPED_TRACE(reference.name);
        const auto psf = RasterizePsf({reference.radius, reference.blades,
                                       reference.rotation, reference.roundness});
        ASSERT_EQ(psf.weights.size(), static_cast<size_t>(reference.side * reference.side));
        double energy = 0;
        for (size_t i = 0; i < psf.weights.size(); ++i) {
            EXPECT_NEAR(psf.weights[i], reference.weights[i], 1e-7f);
            energy += psf.weights[i];
        }
        EXPECT_NEAR(energy, 1.0, 1e-6);
    }
}

TEST(Psf, FieldBankAndBilinearSampleMatchNumPy) {
    const Aperture aperture{4.5f, 5, 19, 0.25f};
    const auto bank = BuildFieldPsfBank(aperture, 5, -0.6f * 4.5f * 0.8f);
    const auto corner = SampleFieldPsf(bank, 5, 0, 0);
    const auto middle = SampleFieldPsf(bank, 5, 0.5f, 0.5f);
    const auto blend = SampleFieldPsf(bank, 5, 0.625f, 0.375f);
    for (size_t i = 0; i < corner.weights.size(); ++i) {
        EXPECT_NEAR(corner.weights[i], kField_corner[i], 1e-7f);
        EXPECT_NEAR(middle.weights[i], kField_mid[i], 1e-7f);
        EXPECT_NEAR(blend.weights[i], kField_blend[i], 1e-7f);
    }
}

TEST(Psf, RejectsInvalidSettings) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(RasterizePsf({-1}), std::invalid_argument);
    EXPECT_THROW(RasterizePsf({17}), std::invalid_argument);
    EXPECT_THROW(RasterizePsf({4, 2}), std::invalid_argument);
    EXPECT_THROW(RasterizePsf({4, 17}), std::invalid_argument);
    EXPECT_THROW(RasterizePsf({4, 5, nan}), std::invalid_argument);
    EXPECT_THROW(RasterizePsf({4, 5, 0, 1.1f}), std::invalid_argument);
    EXPECT_THROW(RasterizePsf({4}, nan), std::invalid_argument);
    EXPECT_THROW(BuildFieldPsfBank({4}, 0, 0), std::invalid_argument);
    EXPECT_THROW(SampleFieldPsf({}, 5, 0, 0), std::invalid_argument);
}
