#pragma once

// Small, fixed stereo windows. The first camera defines the coordinate frame.
// Each landmark sees at most seven cameras, one observation per camera.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace stereo_window {

constexpr int max_cameras = 7;
constexpr int max_points = 18000;
constexpr int max_observations = 2 * max_points;
using Vec = std::array<double, 3>;
using Block = std::array<Vec, 3>;

inline void check(bool valid, const char* message) {
  if (!valid) throw std::invalid_argument(message);
}

struct Lost : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Calibration {
  double f, cx, cy, offset, baseline;
  void validate() const {
    check(f > 10 && f < 10000 && cx >= 0 && cx < 2048 && cy >= 0 && cy < 1536 &&
              std::abs(offset) < 2048 && baseline >= .01 && baseline < 2,
          "invalid stereo calibration");
  }
};

struct Observation {
  int camera;
  Vec pixel;
};

struct Cross {
  int offset;
  std::array<std::array<double, 6>, 3> value{};
};

// Lower triangular factor for a symmetric 3x3 landmark block.
struct Lower {
  double a, b, c, d, e, f;

  static double root(double value) {
    if (!(value > 0 && std::isfinite(value))) throw Lost("singular_landmark");
    return std::sqrt(value);
  }

  explicit Lower(const Block& m)
      : a(root(m[0][0] + 1.e-9)),
        b(m[1][0] / a),
        c(root(m[1][1] + 1.e-9 - b*b)),
        d(m[2][0] / a),
        e((m[2][1] - b*d) / c),
        f(root(m[2][2] + 1.e-9 - d*d - e*e)) {}

  void left(double& x, double& y, double& z) const {
    x /= a;
    y = (y - b*x) / c;
    z = (z - d*x - e*y) / f;
  }

  void right(Vec& p) const {
    p[2] /= f;
    p[1] = (p[1] - e*p[2]) / c;
    p[0] = (p[0] - b*p[1] - d*p[2]) / a;
  }
};

struct Leaf {
  Lower lower;
  Vec rhs;
  std::size_t end;
};

class Reduction {
 public:
  int n;
  std::vector<double> h, rhs, squared;
  std::vector<Leaf> leaves;
  std::vector<Cross> cross;

  Reduction(int cameras, int points, int observations) : n(0) {
    check(cameras >= 2 && cameras <= max_cameras && points >= 1 &&
              points <= max_points && observations >= 2*points &&
              observations <= max_observations, "invalid problem size");
    n = 6 * (cameras - 1);
    h.resize(n*n);
    rhs.resize(n);
    squared.resize(observations);
    leaves.reserve(points);
    cross.reserve(observations);
  }

  void project(const Block& m, Vec v) {
    const auto start = leaves.empty() ? 0u : leaves.back().end;
    const Lower lower(m);
    lower.left(v[0], v[1], v[2]);
    for (auto k=start; k<cross.size(); ++k) {
      auto& x = cross[k];
      auto& t = x.value;
      for (int j=0; j<6; ++j) {
        lower.left(t[0][j],t[1][j],t[2][j]);
        rhs[x.offset+j] -= t[0][j]*v[0] + t[1][j]*v[1] + t[2][j]*v[2];
      }
    }
    // Only the cameras sharing this landmark have a non-zero coupling.
    for (auto i=start; i<cross.size(); ++i) {
      const auto& a = cross[i];
      for (auto j=start; j<cross.size(); ++j) {
        const auto& b = cross[j];
        for (int r=0; r<6; ++r) {
          auto* row = h.data() + (a.offset+r)*n + b.offset;
          const auto& x = a.value;
          const auto& y = b.value;
          for (int s=0; s<6; ++s) {
            row[s] -= x[0][r]*y[0][s] + x[1][r]*y[1][s] + x[2][r]*y[2][s];
          }
        }
      }
    }
    leaves.push_back({lower,v,cross.size()});
  }

  void recover(const double* delta, double* out) const {
    std::size_t cursor = 0;
    for (const auto& leaf : leaves) {
      auto v = leaf.rhs;
      while (cursor < leaf.end) {
        const auto& t = cross[cursor++];
        for (int i=0; i<3; ++i) {
          for (int j=0; j<6; ++j) v[i] -= t.value[i][j]*delta[t.offset+j];
        }
      }
      leaf.lower.right(v);
      for (const auto x:v) {
        if (!std::isfinite(x)) throw Lost("nonfinite_step");
        *out++ = x;
      }
    }
  }
};

class Problem {
  Calibration cal;
  int cameras_, points_;
  std::vector<int> offsets;
  std::vector<Observation> data;

  void observe(Reduction& out, int i, const double* pose, const double* p,
               double variance, double disparity, double ratio, Block& m, Vec& v) const {
    const auto& item = data[i];
    const auto* r = pose + 16*item.camera;
    Vec q{};
    for (int k=0; k<3; ++k) {
      const auto* t = r + 4*k;
      q[k] = t[0]*p[0] + t[1]*p[1] + t[2]*p[2] + t[3];
    }
    const auto [x,y,z] = q;
    if (!(z > .15) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
      throw Lost("invalid_landmark");
    const double scale = cal.f / z;
    const Vec image{x*scale, y*scale, cal.baseline*scale};
    const bool valid = std::isfinite(item.pixel[2]);
    const Vec e{item.pixel[0] - (image[0] + cal.cx), item.pixel[1] - (image[1] + cal.cy),
                valid ? item.pixel[2] - (image[2] - cal.offset) : 0.};
    const auto xy = e[0]*e[0] + e[1]*e[1];
    out.squared[i] = xy;
    const double w = 1. / (1. + xy/variance);
    const double de = e[2]/disparity;
    const Vec weight{w,w,valid ? ratio / (1. + de*de) : 0.};
    const int off = (item.camera - 1)*6;
    if (item.camera) out.cross.push_back({off,{}});
    for (int k=0; k<3; ++k) {
      const double dx = (k==0 ? scale : 0.);
      const double dy = (k==1 ? scale : 0.);
      const double dz = -image[k]/z;
      Vec g{};
      for (int j=0; j<3; ++j) g[j] = dx*r[j] + dy*r[4+j] + dz*r[8+j];
      for (int l=0; l<3; ++l) {
        const auto u = g[l]*weight[k];
        v[l] += u*e[k];
        for (int j=0; j<=l; ++j) m[l][j] += u*g[j];
      }
      if (!item.camera) continue;
      const double a[6] = {dx,dy,dz,y*dz-z*dy,z*dx-x*dz,x*dy-y*dx};
      auto& cross = out.cross.back().value;
      for (int l=0; l<3; ++l) {
        const double u = g[l]*weight[k];
        for (int j=0; j<6; ++j) cross[l][j] += u*a[j];
      }
      for (int l=0; l<6; ++l) {
        const double u = a[l]*weight[k];
        out.rhs[off+l] += u*e[k];
        auto* row = out.h.data() + (off+l)*out.n + off;
        for (int j=0; j<6; ++j) row[j] += u*a[j];
      }
    }
  }

 public:
  Problem(Calibration calibration, int cameras, int points, int count,
          const std::int64_t* view, const std::int64_t* point, const double* pixel)
      : cal(calibration), cameras_(cameras), points_(points) {
    cal.validate();
    check(cameras >= 2 && cameras <= max_cameras && points >= 1 &&
              points <= max_points && count >= 2*points && count <= max_observations,
          "invalid window dimensions");
    offsets.assign(points+1,0);
    std::vector<unsigned> seen(points);
    for (int i=0; i<count; ++i) {
      check(point[i]>=0 && point[i]<points && view[i]>=0 && view[i]<cameras,
            "observation index");
      const auto bit = 1u << view[i];
      auto& mask = seen[point[i]];
      check(!(mask & bit), "duplicate observation");
      mask |= bit;
      ++offsets[point[i]+1];
    }
    for (int k=1; k<=points; ++k) {
      check(offsets[k]>=2, "unobserved landmark");
      offsets[k] += offsets[k-1];
    }
    auto position = offsets;
    data.resize(count);
    for (int i=0; i<count; ++i) {
      const auto* t = pixel + 3*i;
      check(std::isfinite(t[0]) && std::isfinite(t[1]) && !std::isinf(t[2]),
            "invalid measurement");
      data[position[point[i]]++] = {static_cast<int>(view[i]),{t[0],t[1],t[2]}};
    }
  }

  int cameras() const { return cameras_; }
  int points() const { return points_; }

  Reduction reduce(const double* poses, const double* points,
                   double width, double ratio) const {
    check(width >= .1 && width <= 10. && ratio >= .1 && ratio <= 10.,
          "invalid robust weights");
    Reduction out(cameras_, points_, static_cast<int>(data.size()));
    const auto disparity = std::max(.45, .7*width);
    for (int k=0; k<points_; ++k) {
      Block m{};
      Vec v{};
      for (int i=offsets[k]; i<offsets[k+1]; ++i)
        observe(out,i,poses,points+3*k,width*width,disparity,ratio,m,v);
      out.project(m,v);
    }
    return out;
  }
};
}  // namespace stereo_window
