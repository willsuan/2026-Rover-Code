#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ground_alignment {

// The crop, rectification and focal length are those of the reference rig.
constexpr int width = 192;
constexpr int height = 120;
constexpr int channels = 3;
constexpr int elements = channels * width * height;
constexpr int maximum = 630;
constexpr int count = 118;
constexpr double focal = 109.0;
constexpr double cx = 95.25;
constexpr double cy = 59.25;
using Vector = std::array<double, 3>;
using Matrix = std::array<Vector, 3>;

inline void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}

inline double dot(const Vector& row, const Vector& u) {
  return row[0] * u[0] + row[1] * u[1] + row[2] * u[2];
}

inline Vector times(const Matrix& r, const Vector& u) {
  return {dot(r[0], u), dot(r[1], u), dot(r[2], u)};
}

struct Sample {
  Vector xyz;
  double grey;
};

struct Grid {
  const float* field;
  std::array<Sample, maximum> observations{};
  int size = 0;

  explicit Grid(const float* source, std::size_t length) : field(source) {
    require(source != nullptr && length == elements, "invalid spatial gradient");
  }

  void append(Vector x, double value) {
    require(size >= 0 && size < maximum && std::isfinite(value) && value >= 0 && value <= 255,
            "invalid measurement grid");
    for (double z : x) require(std::abs(z) < 20, "invalid ground point");
    observations[size++] = {x, value};
  }
};

struct Warp {
  double u, v;
  double a, b;
  double z;

  bool inside() const {
    return z >= 0.25 && u >= 3 && u < width - 3 && v >= 3 && v < 81;
  }
};

inline Warp project(const Vector& p, const Vector& delta) {
  const double z = p[2] + delta[2];
  if (!(z >= 0.25)) return {-1, -1, 0, 0, z};
  const double scale = focal / z;
  const double a = (p[0] + delta[0]) * scale;
  const double b = (p[1] + delta[1]) * scale;
  return {a + cx, b + cy, a, b, z};
}

// Quantize to 1/32 px like a float-map bilinear OpenCV remap. Interpolate
// the unsigned grayscale and the two 1/8-quantized gradients identically.
class Footprint {
  const float* top_;
  const float* bottom_;
  float r_, s_;

 public:
  explicit Footprint(const Grid& image, const Warp& w) {
    require(w.inside(), "point outside registration crop");
    const long u = std::lrintf(32.f * static_cast<float>(w.u));
    const long v = std::lrintf(32.f * static_cast<float>(w.v));
    const long x = u >> 5;
    const long y = v >> 5;
    top_ = image.field + channels * (width * y + x);
    bottom_ = top_ + width * channels;
    r_ = static_cast<float>(u & 31) / 32.f;
    s_ = static_cast<float>(v & 31) / 32.f;
  }

  double sample(int channel) const {
    require(channel >= 0 && channel < channels, "invalid image component");
    const auto a = top_[channel] * (1.f - r_) + top_[channel + channels] * r_;
    const auto b = bottom_[channel] * (1.f - r_) + bottom_[channel + channels] * r_;
    const float value = a * (1.f - s_) + b * s_;
    require(std::isfinite(value) && std::abs(value) <= 255, "invalid pixel");
    return value;
  }
};

inline double error(const Grid& grid, const Vector& offset, double gain) {
  require(grid.size > 0 && grid.size <= maximum && gain >= 0.5 && gain <= 2,
          "invalid search inputs");
  double cost = 0;
  for (int i = 0; i < grid.size; i += 3) {
    const auto& p = grid.observations[i];
    const auto w = project(p.xyz, offset);
    if (!w.inside()) {
      cost += 0.65;
      continue;
    }
    const double pixel = Footprint(grid, w).sample(0);
    const double e = (pixel - gain * p.grey) / 12;
    cost += 1.0 - 1.0 / (1.0 + e * e);
  }
  return cost / ((grid.size + 2) / 3);
}

struct Linearization {
  // Each row corresponds to one measurement inside the valid crop.
  std::array<double, maximum> residual{};
  std::array<double, 4 * maximum> jacobian{};
  int used = 0;
};

inline void linearize(const Grid& grid, const Matrix& matrix, const Vector& x,
                      double gain, bool reverse, Linearization& result) {
  require(grid.size > 0 && grid.size <= maximum && gain >= .5 && gain <= 2,
          "invalid refinement inputs");
  const auto offset = times(matrix, x);
  result.used = 0;
  for (int i = 0; i < grid.size; ++i) {
    const auto& p = grid.observations[i];
    const auto w = project(p.xyz, offset);
    // Coarse search keeps a point at 250 mm. Derivatives need >250 mm.
    if (!w.inside() || w.z <= 0.25) continue;
    const Footprint f(grid, w);
    const double g = f.sample(0);
    const double gx = f.sample(1);
    const double gy = f.sample(2);
    const Vector grad{gx * focal / w.z, gy * focal / w.z,
                      (-gx * w.a - gy * w.b) / w.z};
    const auto j = result.used++;
    result.residual[j] = reverse ? p.grey - gain * g : g - gain * p.grey;
    for (int k = 0; k < 3; ++k) {
      const double value = grad[0] * matrix[0][k] + grad[1] * matrix[1][k] +
                           grad[2] * matrix[2][k];
      result.jacobian[4 * j + k] = reverse ? -gain * value : value;
    }
    result.jacobian[4 * j + 3] = reverse ? -g : -p.grey;
  }
}

}  // namespace ground_alignment
