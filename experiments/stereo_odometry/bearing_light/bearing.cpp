// Signed stereo and normalized, bidirectional alignment on a rectified image pair.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace py = pybind11;

namespace {
using Byte = std::uint8_t;
using Sum = std::uint32_t;
using Image = py::array_t<Byte, py::array::c_style>;
using Values = py::array_t<double, py::array::c_style>;
constexpr int W = 512;
constexpr int H = 384;
constexpr int R = 6;
constexpr int Side = 2 * R + 1;
constexpr int Count = Side * Side;
constexpr int Negative = 4;
constexpr int Positive = 128;
constexpr int Limits = Positive + Negative + 1;
constexpr int Stripe = Side + Limits - 1;
constexpr double Missing = std::numeric_limits<double>::quiet_NaN();
static_assert(std::uint64_t{255 * 16} * (255 * 16) * Count <
              std::numeric_limits<Sum>::max());

bool aligned(const Values& data) {
  return reinterpret_cast<std::uintptr_t>(data.data()) % alignof(double) == 0;
}

void validate(const Image& a, const Image& b, const Values& points) {
  for (const Image* im : {&a, &b}) {
    if (im->ndim() != 2 || im->shape(0) != H || im->shape(1) != W)
      throw std::invalid_argument("expected one 512 x 384 image");
  }
  if (points.ndim() != 2 || points.shape(1) != 2 || points.shape(0) > H * W ||
      !aligned(points))
    throw std::invalid_argument("expected N x 2 image coordinates");
}

// Both eyes use the same fractional offset at each integer candidate disparity.
// Four extra bits preserve weak, subpixel texture without overflowing a dot sum.
struct Kernel {
  double a, b, c, d;
  Kernel(double u, double v)
      : a(16 * (1 - u) * (1 - v)), b(16 * u * (1 - v)),
        c(16 * (1 - u) * v), d(16 * u * v) {}
  void gather(const Byte* p, int n, Sum* out) const {
    for (int j = 0; j < n; ++j)
      out[j] = static_cast<Sum>(a * p[j] + b * p[j + 1] +
                                c * p[j + W] + d * p[j + W + 1] + .5);
  }
};

double disparity(const Byte* a, const Byte* b, double x, double y, bool reverse) {
  if (!(x >= R + Negative && x < W - 1 - R - Negative &&
        y >= R && y < H - 1 - R))
    return Missing;
  const int ix = static_cast<int>(x), iy = static_cast<int>(y);
  const int reach = std::min(Positive, reverse ? W - 2 - R - ix : ix - R);
  const int span = reach + Negative;
  const int first = reverse ? Negative : reach;
  const Kernel sample(x - ix, y - iy);
  Sum at = 0, aa = 0;
  std::array<Sum, Stripe> mean{}, power{};
  std::array<Sum, Limits> dot{};
  for (int row = iy - R; row <= iy + R; ++row) {
    const int start = row * W + ix - R;
    Sum patch[Side], line[Stripe];
    sample.gather(a + start, Side, patch);
    sample.gather(b + start - first, span + Side, line);
    for (int i = 0; i < span + Side; ++i) {
      mean[i] += line[i];
      power[i] += line[i] * line[i];
    }
    for (int i = 0; i < Side; ++i) {
      const Sum v = patch[i];
      at += v;
      aa += v * v;
      for (int k = 0; k <= span; ++k)
        dot[k] += v * line[i + k];
    }
  }
  const double left = double(Count) * aa - double(at) * at;
  if (left <= 0.) return Missing;
  Sum bt = 0, bb = 0;
  for (int i = 0; i < Side - 1; ++i) {
    bt += mean[i];
    bb += power[i];
  }
  std::array<double, Limits> scores{};
  int best = 0;
  for (int k = 0; k <= span; ++k) {
    bt += mean[k + Side - 1];
    bb += power[k + Side - 1];
    const double right = double(Count) * bb - double(bt) * bt;
    const double ab = double(Count) * dot[k] - double(at) * bt;
    scores[k] = right > 0. ? ab / std::sqrt(left * right) : -1.;
    if (scores[k] > scores[best]) best = k;
    bt -= mean[k];
    bb -= power[k];
  }
  const double peak = scores[best];
  if (best == 0 || best == span || peak < .80) return Missing;
  for (int k = 0; k <= span; ++k) {
    if (std::abs(k - best) > 2 && peak - scores[k] < .055)
      return Missing;
  }
  const double low = scores[best - 1], high = scores[best + 1];
  const double curve = 2 * peak - low - high;
  if (curve < .012) return Missing;
  const double center = best + .5 * (high - low) / curve;
  return reverse ? center - first : first - center;
}

Values stereo(const Image& a, const Image& b, const Values& p, bool reverse) {
  validate(a, b, p);
  const int n = static_cast<int>(p.shape(0));
  Values out(n);
  const double* xy = p.data();
  for (int i = 0; i < n; ++i)
    out.mutable_data()[i] = disparity(a.data(), b.data(), xy[2*i], xy[2*i + 1], reverse);
  return out;
}

struct Point {
  double x, y;
};

struct Jacobian {
  double a, b, c, d;
  Point apply(Point p) const {
    return {a * p.x + b * p.y, c * p.x + d * p.y};
  }
  double det() const { return a * d - b * c; }
  Jacobian inverse() const {
    const double k = 1. / det();
    return {k * d, -k * b, -k * c, k * a};
  }
  bool supported() const {
    return det() > .35 && det() < 3. &&
           a * a + b * b + c * c + d * d < 6.;
  }
};

double pixel(const Byte* im, double x, double y) {
  // All centers and full footprints must be checked before entry.
  const int u = static_cast<int>(x), v = static_cast<int>(y);
  const double fx = x - u, fy = y - v;
  const Byte* b = im + v * W + u;
  return (1. - fy) * ((1. - fx) * b[0] + fx * b[1]) +
         fy * ((1. - fx) * b[W] + fx * b[W + 1]);
}

using Patch = std::array<double, Count>;

double project(Patch& v, bool plane) {
  double sum = 0., dx = 0., dy = 0.;
  int k = 0;
  for (int j = -R; j <= R; ++j) {
    for (int i = -R; i <= R; ++i, ++k) {
      sum += v[k];
      if (plane) {
        dx += i * v[k];
        dy += j * v[k];
      }
    }
  }
  constexpr double Moment = Count * R * (R + 1.) / 3.;
  sum /= Count;
  dx /= Moment;
  dy /= Moment;
  double energy = 0.;
  k = 0;
  for (int j = -R; j <= R; ++j) {
    for (int i = -R; i <= R; ++i, ++k) {
      v[k] -= sum + dx * i + dy * j;
      energy += v[k] * v[k];
    }
  }
  return std::sqrt(energy / Count);
}

double normalize(Patch& values, bool plane) {
  const double sd = project(values, plane);
  if (sd < .75) return 0.;
  for (double& x : values) x /= sd;
  return sd;
}

void derivative(Patch& row, const Patch& ref, bool plane, double sd) {
  project(row, plane);
  double scale = 0.;
  for (int i = 0; i < Count; ++i) scale += row[i] * ref[i];
  scale /= Count;
  for (int i = 0; i < Count; ++i) row[i] = (row[i] - ref[i] * scale) / sd;
}

bool on_image(Point p, double width, double height) {
  // One full pixel of margin also covers rounding at a warped edge.
  return p.x >= width + 1. && p.y >= height + 1. &&
         p.x <= W - 2. - width && p.y <= H - 2. - height;
}

// Local inverse-compositional translation with a fixed camera-predicted warp.
// Normalize each patch after removing its constant or affine illumination field.
bool refine(const Byte* a, const Byte* b, Point p, Point& q, Jacobian m,
            bool plane, double& score) {
  if (!on_image(p, R + .5, R + .5)) return false;
  const double w = R * (std::abs(m.a) + std::abs(m.b));
  const double h = R * (std::abs(m.c) + std::abs(m.d));
  Patch fixed, current, gx, gy;
  std::array<Point, Count> offset;
  int k = 0;
  for (int j = -R; j <= R; ++j) {
    for (int i = -R; i <= R; ++i, ++k) {
      const double x = p.x + i, y = p.y + j;
      fixed[k] = pixel(a, x, y);
      gx[k] = pixel(a, x + .5, y) - pixel(a, x - .5, y);
      gy[k] = pixel(a, x, y + .5) - pixel(a, x, y - .5);
      offset[k] = m.apply({double(i), double(j)});
    }
  }
  const double sd = normalize(fixed, plane);
  if (sd == 0.) return false;
  derivative(gx, fixed, plane, sd);
  derivative(gy, fixed, plane, sd);
  const Point seed = q;
  bool finish = false;
  for (int step = 0; step <= 14; ++step) {
    if (!on_image(q, w, h) || std::hypot(q.x - seed.x, q.y - seed.y) > 5.)
      return false;
    for (int i = 0; i < Count; ++i)
      current[i] = pixel(b, q.x + offset[i].x, q.y + offset[i].y);
    if (normalize(current, plane) == 0.) return false;
    if (finish || step == 14) {
      score = 0.;
      for (int i = 0; i < Count; ++i) score += current[i] * fixed[i];
      score /= Count;
      return score >= .70;
    }
    double xx = 0., xy = 0., yy = 0., x = 0., y = 0.;
    const double scale = step < 2 ? .25 : 1.;
    for (int i = 0; i < Count; ++i) {
      const double r = fixed[i] - current[i];
      const double weight = 1. / (1. + scale * r * r);
      xx += weight * gx[i] * gx[i];
      xy += weight * gx[i] * gy[i];
      yy += weight * gy[i] * gy[i];
      x += weight * gx[i] * r;
      y += weight * gy[i] * r;
    }
    const double determinant = xx * yy - xy * xy;
    if (!(determinant > .001 * Count * (xx + yy))) return false;
    const Point delta = m.apply({(yy * x - xy * y) / determinant,
                                 (xx * y - xy * x) / determinant});
    const double length = std::hypot(delta.x, delta.y);
    const double gain = 1. / std::max(1., length);
    q.x += gain * delta.x;
    q.y += gain * delta.y;
    finish = length < .005;
  }
  return false;
}

Values track(const Image& a, const Image& b, const Values& p,
             const Values& q, const Values& warp, bool plane) {
  validate(a, b, p);
  const int n = static_cast<int>(p.shape(0));
  if (q.ndim() != 2 || q.shape(0) != n || q.shape(1) != 2 ||
      warp.ndim() != 3 || warp.shape(0) != n || warp.shape(1) != 2 ||
      warp.shape(2) != 2 || !aligned(q) || !aligned(warp))
    throw std::invalid_argument("unpaired image predictions");
  Values out({n, 5});
  const double* start = p.data();
  const double* seed = q.data();
  const double* jac = warp.data();
  for (int i = 0; i < n; ++i) {
    double* result = out.mutable_data() + 5 * i;
    std::fill_n(result, 5, Missing);
    const Point p0{start[2*i], start[2*i+1]};
    Point q0{seed[2*i], seed[2*i+1]};
    const Jacobian m{jac[4*i], jac[4*i+1], jac[4*i+2], jac[4*i+3]};
    if (!m.supported() || !m.inverse().supported()) continue;
    Point back = p0;
    double c0, c1;
    if (!refine(a.data(), b.data(), p0, q0, m, plane, c0) ||
        !refine(b.data(), a.data(), q0, back, m.inverse(), plane, c1))
      continue;
    const Point error{back.x - p0.x, back.y - p0.y};
    const double length = std::hypot(error.x, error.y);
    if (!(length < .4)) continue;
    const Point adjust = m.apply(error);
    const Point final{q0.x - .5 * adjust.x, q0.y - .5 * adjust.y};
    if (std::hypot(final.x - seed[2*i], final.y - seed[2*i+1]) > 5.) continue;
    result[0] = final.x;
    result[1] = final.y;
    result[2] = c0;
    result[3] = c1;
    result[4] = length;
  }
  return out;
}
}  // namespace

PYBIND11_MODULE(_stereo_bearing, m) {
  m.doc() = "Independent signed stereo and illumination-invariant temporal bearings.";
  m.def("stereo", &stereo, py::arg("first").noconvert(), py::arg("second").noconvert(),
        py::arg("points").noconvert(), py::arg("reverse") = false);
  m.def("track", &track, py::arg("first").noconvert(), py::arg("second").noconvert(),
        py::arg("points").noconvert(), py::arg("predictions").noconvert(),
        py::arg("jacobian").noconvert(), py::arg("plane") = false);
}
