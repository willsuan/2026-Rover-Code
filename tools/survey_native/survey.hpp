// One static exposure. This fixture never creates a depth sample in a hole.
#pragma once

#include "../stereo_preview/projection.hpp"

namespace survey_native {
using namespace stereo_preview;
constexpr int Channels = 16;
constexpr double Focal = 218, Cx = 191.5, Cy = 119.5;
constexpr double Units = 16, Scale = Focal * 0.12 * Units;
constexpr Vec Offset{0.08, 0, 0.344};
constexpr Vec AxisX{0, -1, 0};
constexpr Vec AxisY{-.5, 0, -.8660254037844386};
constexpr Vec AxisZ{.8660254037844386, 0, -.5};

struct Patch {
  Result preview;
  std::array<float, Channels * Cells> layers{};
};

struct Axes {
  Vec forward, left, normal;
  double base;

  explicit Axes(Vec plane) {
    const auto length = std::sqrt(1 + plane.x * plane.x + plane.y * plane.y);
    normal = Vec{-plane.x, -plane.y, 1}.scaled(1 / length);
    const Vec horizontal = Vec{1,0,0} + normal.scaled(-normal.x);
    forward = horizontal.scaled(1 / std::sqrt(horizontal.dot(horizontal)));
    left = normal.cross(forward);
    base = plane.z / length;
  }
};

struct Return {
  int cell;
  double height, x, y;
};

inline float residual(const std::uint16_t* data, const Vec& delta) {
  const double depth = delta.dot(AxisZ);
  require(depth > .1 && std::isfinite(depth), "projected depth");
  const double u = (Focal * delta.dot(AxisX) / depth + Cx - 1) * .5;
  const double v = (Focal * delta.dot(AxisY) / depth + Cy - 1) * .5;
  if (!(u > -1 && v > -1 && u < Width && v < Height)) return 0;
  const int x = static_cast<int>(std::floor(u));
  const int y = static_cast<int>(std::floor(v));
  const double a = u - x, b = v - y;
  const double expected = Scale / depth;
  const double denominator = std::max(.5 * Units, .085 * expected);
  double result = 0;
  for (int j = 0; j < 2; ++j) {
    if (y+j < 0 || y+j >= Height) continue;
    for (int i = 0; i < 2; ++i) {
      if (x+i < 0 || x+i >= Width) continue;
      auto value = data[(y+j)*Width+x+i];
      if (!value) continue;
      const double d = (value - expected) / denominator;
      result += (j ? b : 1-b) * (i ? a : 1-a) * std::clamp(d, -1., 1.);
    }
  }
  return static_cast<float>(result);
}

// Coverage and the median use exactly the same returns as the feature vector.
inline int accumulate(const std::vector<Observation>& points, const Axes& axes,
                      const std::uint16_t* data, bool project_rays, Patch& out) {
  std::vector<Return> samples;
  samples.reserve(points.size());
  std::array<int, Cells+1> bounds{};
  for (const auto& p : points) {
    const double x = (axes.forward.dot(p.position)-MinX)/CellSize - .5;
    const double y = (axes.left.dot(p.position)-MinY)/CellSize - .5;
    const double z = axes.normal.dot(p.position)-axes.base;
    const int col = static_cast<int>(std::floor(x+.5));
    const int row = static_cast<int>(std::floor(y+.5));
    if (col < 0 || row < 0 || col >= Columns || row >= Rows || std::abs(z) >= .24) continue;
    const int k = row * Columns + col;
    ++bounds[k+1];
    samples.push_back({k,z,x-col,y-row});
  }
  for (int k = 0; k < Cells; ++k) bounds[k+1] += bounds[k];
  auto cursor = bounds;
  std::vector<double> values(samples.size());
  struct Stats {
    double z{}, x{}, y{};
    int high{}, very_high{};
  };
  std::vector<Stats> sums(Cells);
  for (const auto& sample : samples) {
    const auto k = sample.cell;
    values[cursor[k]++] = sample.height;
    auto& s = sums[k];
    s.z += sample.height;
    s.x += sample.x;
    s.y += sample.y;
    s.high += sample.height >= .05;
    s.very_high += sample.height >= .09;
  }
  int measured = 0;
  for (int k = 0; k < Cells; ++k) {
    const int col = k % Columns, row = k / Columns;
    const auto n = bounds[k+1] - bounds[k];
    auto put = [&](int i, double v) { out.layers[i*Cells+k] = static_cast<float>(v); };
    put(13, n == 0);
    put(14, (col+.5)/Columns);
    put(15, 2*(row+.5)/Rows-1);
    if (project_rays) {
      const Vec point = axes.forward.scaled(MinX+(col+.5)*CellSize)
                       + axes.left.scaled(MinY+(row+.5)*CellSize) + Offset.scaled(-1);
      put(9, residual(data, point + axes.normal.scaled(axes.base+.041)));
      put(10, residual(data, point + axes.normal.scaled(axes.base+.082)));
    }
    if (!n) continue;
    auto start = values.begin() + bounds[k];
    std::sort(start, start+n);
    const auto q = [&](int rank) { return start[n-1-rank]; };
    const double med = .5 * (q(n/2)+q((n-1)/2));
    const double lo = q(3*n/4), hi = q((n-1)/4);
    const auto& s = sums[k];
    put(0,med/.1);
    put(1,lo/.1);
    put(2,hi/.1);
    put(3,q(0)/.1);
    put(4,s.z/n/.1);
    put(5,static_cast<double>(s.high)/n);
    put(6,static_cast<double>(s.very_high)/n);
    put(7,(hi-lo)/.1);
    put(8,std::min(1., std::sqrt(n)/4));
    put(11,s.x/n*2);
    put(12,s.y/n*2);
    if (n < 2) continue;
    ++measured;
    out.preview.grid[k] = static_cast<float>(med);
    out.preview.grid[Cells+k] = static_cast<float>(std::min(1., n/6.));
  }
  return measured;
}

class Projector {
 public:
  // Optical axes, stride, pixel origin and disparity units are a single
  // contract for this fixture. Never substitute intrinsics at runtime.
  Projector() {
    rays_.reserve(Pixels);
    for (int row = 0; row < Height; ++row) {
      for (int col = 0; col < Width; ++col) {
        rays_.push_back(AxisX.scaled((2*col+1-Cx)/Focal)
                      + AxisY.scaled((2*row+1-Cy)/Focal) + AxisZ);
      }
    }
  }

  Patch project(const std::uint16_t* data, std::size_t length, bool project_rays) const {
    require(data && length == Pixels, "one disparity frame required");
    std::vector<Observation> points;
    points.reserve(Pixels);
    for (int i = 0; i < Pixels; ++i) {
      if (!data[i]) continue;
      const double z = Scale/data[i];
      const Vec v = Offset + rays_[i].scaled(z);
      if (v.x>.61 && v.x<3.25 && std::abs(v.y)<1.48 && v.z>-.74 && v.z<-.08) {
        points.push_back({v,.020+.004*z*z,std::max(.15,1/(1+.35*z*z))});
      }
    }
    Patch out;
    auto& result = out.preview;
    result.points = static_cast<int>(points.size());
    Vec plane{};
    if (!estimate(points,plane)) return out;
    if (accumulate(points,Axes(plane),data,project_rays,out) < 110) {
      result.status = Status::Sparse;
      result.grid.fill(0);
      out.layers.fill(0);
      return out;
    }
    result.status = Status::OK;
    result.plane = plane;
    return out;
  }

 private:
  std::vector<Vec> rays_;
};
} // namespace survey_native
