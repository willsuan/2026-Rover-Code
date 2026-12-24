// Offline terrain preview from rectified disparity. See terrain_forecast/preview.py.
// A null observation always has an empty grid. No fill across occlusions.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace stereo_preview {

constexpr int Width = 192, Height = 120, Pixels = Height * Width;
constexpr int Columns = 52, Rows = 48, Cells = Columns * Rows;
constexpr double CellSize = 0.05, MinX = 0.50, MinY = -0.5 * Rows * CellSize;

inline void require(bool ok, const char* reason) {
  if (!ok) throw std::invalid_argument(reason);
}

struct Vec {
  double x, y, z;
  bool finite() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
  double dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
  Vec scaled(double s) const { return {x*s, y*s, z*s}; }
  Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
  Vec cross(Vec b) const {
    return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x};
  }
};

// Symmetric normal equations for one plane, in x, y, constant order.
struct Normal {
  double xx{}, xy{}, x{}, yy{}, y{}, one{};
  Vec rhs{};

  void add(Vec v, double w) {
    const double wx = w*v.x, wy = w*v.y;
    xx += wx*v.x;
    xy += wx*v.y;
    x += wx;
    yy += wy*v.y;
    y += wy;
    one += w;
    rhs.x += wx*v.z;
    rhs.y += wy*v.z;
    rhs.z += w*v.z;
  }

  // Eigenvalue extremes of a 3x3 symmetric PSD matrix. Reject a
  // near-degenerate fit before dividing by a small determinant.
  bool conditioned() const {
    const double q = (xx + yy + one) / 3;
    const double a = xx-q, d = yy-q, f = one-q;
    const double p = std::sqrt((a*a + d*d + f*f + 2*(xy*xy+x*x+y*y))/6);
    if (p == 0) return q > 0;
    const double det = a*(d*f-y*y) - xy*(xy*f-x*y) + x*(xy*y-d*x);
    const double ratio = std::clamp(det/(2*p*p*p), -1.0, 1.0);
    const double phi = std::acos(ratio)/3;
    const double largest = q + 2*p*std::cos(phi);
    const double smallest = q + 2*p*std::cos(phi + 2.0943951023931954923);
    return smallest > 0 && largest <= 1200*smallest;
  }

  bool solve(Vec& plane) const {
    if (!conditioned()) return false;
    const double l = xy/xx, r = x/xx;
    const double second = yy - l*xy;
    const double edge = y - l*x;
    const double third = one - r*x - edge*edge/second;
    if (!(xx > 0 && second > 0 && third > 0)) return false;
    const double temp = rhs.y - l*rhs.x;
    plane.z = (rhs.z - r*rhs.x - edge*temp/second)/third;
    plane.y = (temp - edge*plane.z)/second;
    plane.x = (rhs.x - x*plane.z - xy*plane.y)/xx;
    return plane.finite();
  }
};

enum class Status { OK, Ground, Sparse };

struct Result {
  int points{};
  Status status{Status::Ground};
  Vec plane{};
  std::array<float, 2*Cells> grid{};
};

struct Observation {
  Vec position;
  double tolerance, base;
};

inline bool estimate(const std::vector<Observation>& points, Vec& plane) {
  if (points.size() < 500) return false;
  for (int i=0; i<5; ++i) {
    Normal eq;
    for (const auto& p : points) {
      double weight = p.base;
      const auto v = p.position;
      if (i) {
        const double e = (v.z - (v.x*plane.x + v.y*plane.y + plane.z)) / p.tolerance;
        const double k = 1 + e*e;
        weight /= k*k;
      }
      eq.add(v, weight);
    }
    if (!eq.solve(plane)) return false;
  }
  if (std::hypot(plane.x, plane.y) > 0.25 || plane.z <= -0.6 || plane.z >= -0.25) {
    return false;
  }
  std::size_t count = 0;
  for (const auto& p : points) {
    const auto v = p.position;
    const double e = v.z - (v.x*plane.x + v.y*plane.y + plane.z);
    count += std::abs(e) < p.tolerance;
  }
  return count*100 >= points.size()*44;
}

// Count into cells, scatter into contiguous slices and take the two central
// elements locally. This avoids a global sort and per-cell allocations.
inline int measure(const std::vector<Observation>& points, Vec plane, float* grid) {
  const double length = std::sqrt(1 + plane.x*plane.x + plane.y*plane.y);
  const Vec normal = Vec{-plane.x, -plane.y, 1}.scaled(1/length);
  const Vec horizontal = Vec{1,0,0} + normal.scaled(-normal.x);
  const Vec forward = horizontal.scaled(1/std::sqrt(horizontal.dot(horizontal)));
  const Vec left = normal.cross(forward);
  struct Entry { int cell; double height; };
  std::vector<Entry> entries;
  entries.reserve(points.size());
  std::array<int, Cells+1> count{};
  for (const auto& point : points) {
    const auto v = point.position;
    const double h = normal.dot(v) - plane.z/length;
    const int col = static_cast<int>(std::floor((forward.dot(v) - MinX)/CellSize));
    const int row = static_cast<int>(std::floor((left.dot(v) - MinY)/CellSize));
    if (col<0 || col>=Columns || row<0 || row>=Rows || std::abs(h)>=0.24) continue;
    const int cell = row*Columns+col;
    entries.push_back({cell,h});
    ++count[cell+1];
  }
  for (int i=0; i<Cells; ++i) count[i+1] += count[i];
  auto cursor = count;
  std::vector<double> values(entries.size());
  for (const auto& e : entries) values[cursor[e.cell]++] = e.height;
  int observed = 0;
  for (int i=0; i<Cells; ++i) {
    const int n = count[i+1] - count[i];
    if (n < 2) continue;
    auto first = values.begin() + count[i];
    auto last = first + n;
    auto middle = first + n/2;
    std::nth_element(first, middle, last);
    const double low = (n%2) ? *middle : *std::max_element(first,middle);
    grid[i] = static_cast<float>(0.5*(low+*middle));
    grid[i+Cells] = static_cast<float>(std::min(1.0,n/6.0));
    ++observed;
  }
  return observed;
}

class Projector {
 public:
  // Directions are expressed in the predicted body frame per unit of
  // optical depth. They come from the same mount as the reference.
  Projector(const double* directions, std::size_t length, Vec offset, double scale)
      : offset_(offset), scale_(scale) {
    require(directions && length == Pixels*3u && offset.finite() &&
            scale > 0 && scale < 1e6, "camera parameters");
    rays_.reserve(Pixels);
    for (int i=0; i<Pixels; ++i) {
      const auto* d = directions + 3*i;
      Vec ray{d[0],d[1],d[2]};
      require(ray.finite() && ray.dot(ray) < 100, "invalid camera rays");
      rays_.push_back(ray);
    }
  }

  Result project(const std::uint16_t* disparity, std::size_t length) const {
    require(disparity && length == Pixels, "disparity dimensions");
    std::vector<Observation> points;
    points.reserve(Pixels);
    for (int i=0; i<Pixels; ++i) {
      if (!disparity[i]) continue;
      const double z = scale_/disparity[i];
      const Vec v = offset_ + rays_[i].scaled(z);
      if (v.x>0.61 && v.x<3.25 && std::abs(v.y)<1.48 && v.z>-0.74 && v.z<-0.08) {
        points.push_back({v,0.020 + 0.004*z*z, std::max(0.15,1/(1+0.35*z*z))});
      }
    }
    Result result;
    result.points = static_cast<int>(points.size());
    Vec plane{};
    if (!estimate(points,plane)) return result;
    if (measure(points,plane,result.grid.data()) < 110) {
      result.grid.fill(0);
      result.status = Status::Sparse;
      return result;
    }
    result.plane = plane;
    result.status = Status::OK;
    return result;
  }
 private:
  Vec offset_;
  double scale_;
  std::vector<Vec> rays_;
};

}  // namespace stereo_preview
