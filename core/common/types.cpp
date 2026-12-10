#include "common/types.h"

#include <cstddef>

namespace opticalfx {

int RectI::width() const { return x2 - x1; }

int RectI::height() const { return y2 - y1; }

bool RectI::empty() const { return width() <= 0 || height() <= 0; }

bool RectI::contains(int x, int y) const { return x >= x1 && x < x2 && y >= y1 && y < y2; }

bool ImageView::valid() const {
    if (data == nullptr || width <= 0 || height <= 0) return false;
    return row_bytes >= width * 4 * static_cast<int>(sizeof(float));
}

bool ImageView::contains(int x, int y) const { return x >= 0 && x < width && y >= 0 && y < height; }

const float* ImageView::pixel(int x, int y) const {
    if (data == nullptr || !contains(x, y)) return nullptr;
    // The stride is given in bytes, so the row offset must be applied on the
    // byte address before it is read as float.
    const char* row = reinterpret_cast<const char*>(data) + static_cast<std::ptrdiff_t>(y) * row_bytes;
    return reinterpret_cast<const float*>(row) + static_cast<std::ptrdiff_t>(x) * 4;
}

Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

Vec3 operator*(const Vec3& value, float scale) { return {value.x * scale, value.y * scale, value.z * scale}; }

float Dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

}  // namespace opticalfx
