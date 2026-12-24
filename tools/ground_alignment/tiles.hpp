#pragma once

// Tiled direct stereo for the fixed rectified camera. Keep the sampler and
// six-parameter solve in their reference libraries. A whole tile shares one
// reliability multiplier, so its normal equations can be accumulated once.

#include "registration.hpp"

#include <algorithm>

namespace ground_alignment::tiles {

constexpr int x0 = 18, y0 = 22;
constexpr int cols = 156, rows = 56;
constexpr int tile_cols = 12, tile_rows = 8;
constexpr int samples = cols * rows;
constexpr int nx = cols / tile_cols, ny = rows / tile_rows;
constexpr int groups = nx * ny;
static_assert(nx * tile_cols == cols && ny * tile_rows == rows && groups % 2 == 1);

using Parameters = std::array<double, 6>;  // disparity plane, vertical, gain, bias
using Normal = std::array<Parameters, 6>;

struct Projection {
  Parameters q;
  double denom;
  double extra;

  explicit Projection(const Parameters& state) : q(state) {
    for (double v : q) require(std::abs(v) <= 255, "nonfinite or excessive plane");
    denom = 1 - .5 * q[0] / focal;
    require(denom > .8 && denom < 1.2, "excessive tilt");
    require(std::abs(q[3]) <= 2.5 && q[4] > .45 && q[4] < 1.8 && std::abs(q[5]) <= 45,
            "brightness or alignment");
    extra = -.5 * q[1] / (denom * focal);
  }

  double half(double a, double b) const {
    return .5 * ((a * q[0] + b * q[1] + q[2] - .5 * q[3] * q[1] / focal) / denom);
  }

  void maps(float* left, float* right, std::size_t count) const {
    require(left && right && count == 2 * samples, "invalid remap buffers");
    for (int y = 0; y < rows; ++y) {
      const int v = y0 + y;
      const double b = (v - cy) / focal;
      for (int x = 0; x < cols; ++x) {
        const int u = x0 + x;
        const double delta = half((u - cx) / focal, b);
        // Check the unrounded map in both directions, matching the reference.
        require(u - std::abs(delta) >= 2 && u + std::abs(delta) <= width - 3,
                "excessive warp");
        const int k = 2 * (y * cols + x);
        left[k] = static_cast<float>(u + delta);
        left[k + 1] = static_cast<float>(v - .5 * q[3]);
        right[k] = static_cast<float>(u - delta);
        right[k + 1] = static_cast<float>(v + .5 * q[3]);
      }
    }
  }
};

struct System {
  Normal gram{};
  Parameters rhs{};
  double sum = 0;

  void add(const Parameters& jac, double residual, double weight) {
    for (std::size_t r = 0; r < jac.size(); ++r) {
      const double g = jac[r] * weight;
      for (std::size_t c = 0; c <= r; ++c) gram[r][c] += g * jac[c];
      rhs[r] += g * residual;
    }
    sum += weight;
  }

  void combine(const System& tile, double weight) {
    for (std::size_t r = 0; r < rhs.size(); ++r) {
      for (std::size_t c = 0; c <= r; ++c)
        gram[r][c] += weight * tile.gram[r][c];
      rhs[r] += weight * tile.rhs[r];
    }
    sum += weight * tile.sum;
  }
};

struct Fit {
  System normal{};
  double texture_xx = 0, texture_xy = 0, texture_yy = 0;
  double deviation = 0, median_abs = 0;
};

inline Fit accumulate(const Projection& p, const float* left, const float* right,
                      std::size_t count, double scale, bool tiled, bool last) {
  require(left && right && count == samples * channels, "invalid stereo derivatives");
  require(scale == 7.0 || scale == 3.0, "invalid intensity scale");
  const auto& q = p.q;
  std::array<System, groups> systems{};
  std::array<double, groups> offsets{};
  std::array<double, samples> abs_diff;
  Fit result;
  double total = 0, squared = 0;
  for (int y = 0; y < rows; ++y) {
    const double b = (y + y0 - cy) / focal;
    const double bv = (b - .5 * q[3] / focal) / p.denom;
    for (int x = 0; x < cols; ++x) {
      const auto i = y * cols + x;
      const auto k = i * channels;
      const double value = left[k], lx = left[k+1], ly = left[k+2];
      const double rv = right[k], rx = right[k+1], ry = right[k+2];
      // Intensity is centered 8-bit brightness. Derivatives are Sobel / 8.
      require(std::abs(value) <= 256 && std::abs(lx) <= 256 && std::abs(ly) <= 256 &&
              std::abs(rv) <= 256 && std::abs(rx) <= 256 && std::abs(ry) <= 256,
              "invalid remapped measurement");
      const double a = (x + x0 - cx) / focal;
      const double au = (a + p.half(a,b) / focal) / p.denom;
      const double diff = value - q[4] * rv - q[5];
      const double dx = .5 * (lx + q[4] * rx);
      const double dy = -.5 * (ly + q[4] * ry) + p.extra * dx;
      const Parameters j{au * dx, bv * dx, dx / p.denom, dy, -rv, -1};
      const double r = diff / scale;
      const double w = 1. / (1. + r * r);
      auto& sys = systems[(y / tile_rows) * nx + x / tile_cols];
      sys.add(j,diff,w);
      if (last) {
        result.texture_xx += j[2] * j[2];
        result.texture_xy += j[2] * dy;
        result.texture_yy += dy * dy;
        total += value;
        squared += value * value;
        abs_diff[i] = std::abs(diff);
      }
    }
  }
  double center = 0;
  if (tiled) {
    for (int t = 0; t < groups; ++t) {
      const auto& sys = systems[t];
      offsets[t] = sys.rhs[2] / (sys.gram[2][2] + 1.e-4);
    }
    auto sorted = offsets;
    auto it = sorted.begin() + groups / 2;
    std::nth_element(sorted.begin(),it,sorted.end());
    center = *it;
  }
  for (int t = 0; t < groups; ++t) {
    const auto& sys = systems[t];
    const double delta = offsets[t] - center;
    const double disagreement = delta * delta /
        (.07 * .07 + scale * scale / (sys.gram[2][2] + 1.e-4));
    result.normal.combine(sys, 1. / (1. + disagreement));
  }
  if (last) {
    const double mean = total / samples;
    result.deviation = std::sqrt(std::max(0., squared / samples - mean * mean));
    auto it = abs_diff.begin() + samples / 2;
    std::nth_element(abs_diff.begin(),it,abs_diff.end());
    result.median_abs = .5 * (*it + *std::max_element(abs_diff.begin(),it));
  }
  return result;
}
}  // namespace ground_alignment::tiles
