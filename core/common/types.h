// Host-independent primitives shared by every module of the production core.
//
// The core stays free of host SDK headers; the adapter in plugins/ofx owns
// the translation from host data into these types.

#ifndef OPTICALFX_CORE_COMMON_TYPES_H
#define OPTICALFX_CORE_COMMON_TYPES_H

namespace opticalfx {

// Generic two-component vector.
struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

// Generic three-component vector.
struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

// Integer rectangle with exclusive upper bounds, matching the OFX convention.
struct RectI {
    int x1 = 0;
    int y1 = 0;
    int x2 = 0;
    int y2 = 0;

    int width() const;
    int height() const;
    bool empty() const;
    bool contains(int x, int y) const;
};

// Read-only view of a 32-bit float RGBA buffer.
//
// `data` points at the first pixel of the first row. `row_bytes` is the
// stride between rows and may be larger than width * 4 * sizeof(float).
struct ImageView {
    const float* data = nullptr;
    int width = 0;
    int height = 0;
    int row_bytes = 0;

    bool valid() const;
    bool contains(int x, int y) const;
    // Returns nullptr when the coordinate lies outside the image.
    const float* pixel(int x, int y) const;
};

Vec3 operator+(const Vec3& a, const Vec3& b);
Vec3 operator-(const Vec3& a, const Vec3& b);
Vec3 operator*(const Vec3& value, float scale);
float Dot(const Vec3& a, const Vec3& b);

}  // namespace opticalfx

#endif  // OPTICALFX_CORE_COMMON_TYPES_H
