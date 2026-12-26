// Rectified subpixel sampling and horizontal normalized cross correlation.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace py = pybind11;
namespace {
using Pixel = std::uint8_t;
using Corr = std::uint32_t;
using Image = py::array_t<Pixel, py::array::c_style>;
using Points = py::array_t<double, py::array::c_style>;
constexpr int Side = 11;
constexpr int Radius = Side / 2;
constexpr int Width = 128;
constexpr int Samples = Side * Side;
constexpr double Missing = std::numeric_limits<double>::quiet_NaN();
static_assert(std::uint64_t(255 * 16) * (255 * 16) * Samples <
              std::numeric_limits<Corr>::max());

struct Sample {
  int x;
  int y;
  float aa, ab, ba, bb;

  Sample(double u, double v) : x(static_cast<int>(u)), y(static_cast<int>(v)) {
    const float dx = u - x, dy = v - y;
    aa = 16.f * (1.f - dx) * (1.f - dy);
    ab = 16.f * dx * (1.f - dy);
    ba = 16.f * (1.f - dx) * dy;
    bb = 16.f * dx * dy;
  }

  void line(const Pixel* a, int row, int at, int pitch, int count,
            Corr* out) const {
    const auto* top = a + (row + y - Radius) * pitch + x - Radius - at;
    const auto* down = top + pitch;
    for (int j = 0; j < count; j++) {
      float value =
          aa * top[j] + ab * top[j + 1] + ba * down[j] + bb * down[j + 1];
      out[j] = static_cast<Corr>(value + .5f);
    }
  }
};

struct Correlation {
  // Right columns are stored from disparity n through disparity zero. Keep
  // candidate pixels contiguous so the inner products can vectorize.
  std::array<Corr, Width + Side> sum{}, square{}, neighbor{}, cross{};
  Corr total = 0, norm = 0;
  int n;
  bool exact;

  Correlation(int reach, bool interpolate) : n(reach), exact(interpolate) {}
  void add(const Corr* a, const Corr* b) {
    for (int k = 0; k < n + Side; k++) {
      sum[k] += b[k];
      square[k] += b[k] * b[k];
    }
    if (exact)
      for (int k = 0; k < n + Side - 1; k++) neighbor[k] += b[k] * b[k + 1];
    for (int u = 0; u < Side; u++) {
      const Corr q = a[u];
      total += q;
      norm += q * q;
      for (int k = 0; k <= n; k++) cross[k] += q * b[u + k];
    }
  }
  double read(double offset) const {
    const double left = double(norm) * Samples - double(total) * total;
    if (left <= 0.) return Missing;
    std::array<double, Width + 1> val{}, energy{}, dot{}, h{};
    Corr s = 0, t = 0;
    for (int k = 0; k < Side - 1; k++) {
      s += sum[k];
      t += square[k];
    }
    int best = 0;
    for (int k = 0; k <= n; k++) {
      s += sum[k + Side - 1];
      t += square[k + Side - 1];
      const int j = n - k;
      h[j] = s;
      const double e = energy[j] = double(t) * Samples - double(s) * s;
      dot[j] = double(cross[k]) * Samples - double(total) * s;
      val[j] = e > 0 ? dot[j] / std::sqrt(left * e) : -1.;
      if (val[j] > val[best]) best = j;
      s -= sum[k];
      t -= square[k];
    }
    if (best < 2 || best == n || val[best] < .72) return Missing;
    const double peak = val[best];
    for (int j = 0; j <= n; j++) {
      if (std::abs(j - best) > 2 && peak - val[j] < .055) return Missing;
    }
    const double lo = val[best - 1], hi = val[best + 1];
    const double curve = 2 * peak - lo - hi;
    if (curve < .015) return Missing;
    double delta = .5 * (hi - lo) / curve;
    if (exact) {
      // At a fractional displacement, interpolate the two enclosing right
      // patches. Their dot product is linear and their energy is quadratic.
      double quality = peak;
      delta = 0;
      for (int step : {-1, 1}) {
        const int j = best + step;
        const int at = n - std::max(j, best);
        Corr q = 0;
        for (int k = 0; k < Side; k++) q += neighbor[at + k];
        const double cov = double(q) * Samples - h[j] * h[best];
        const double u = dot[best], v = dot[j] - u;
        const double a = energy[best], b = cov - a, c = a + energy[j] - 2 * cov;
        const double denominator = u * c - v * b;
        if (denominator <= 0) continue;
        const double alpha = (v * a - u * b) / denominator;
        if (alpha <= 0 || alpha >= 1) continue;
        const double e = a + alpha * (2 * b + alpha * c);
        if (e <= 0) continue;
        const double score = (u + v * alpha) / std::sqrt(left * e);
        if (score > quality) {
          quality = score;
          delta = alpha * step;
        }
      }
    }
    const double d = best + delta;
    return d + offset > 1.5 ? d : Missing;
  }
};

py::array_t<double> disparities(Image left, Image right, Points points,
                                int span, double offset, bool exact) {
  if (left.ndim() != 2 || right.ndim() != 2 ||
      left.shape(0) != right.shape(0) || left.shape(1) != right.shape(1) ||
      left.shape(0) < Side + 2 || left.shape(0) > 1536 ||
      left.shape(1) < Side + 2 || left.shape(1) > 2048 || points.ndim() != 2 ||
      points.shape(1) != 2 || points.shape(0) > 10000 || span < 1 ||
      span > Width || !std::isfinite(offset))
    throw py::value_error("incompatible patch inputs");
  const int w = left.shape(1), ht = left.shape(0);
  py::array_t<double> results(points.shape(0));
  const double* coords = points.data();
  double* vals = results.mutable_data();
  const Pixel *a = left.data(), *b = right.data();
  for (py::ssize_t i = 0; i < points.shape(0); i++) {
    const double x = coords[2 * i], y = coords[2 * i + 1];
    vals[i] = Missing;
    if (!(x >= Radius + 1 && y >= Radius + 1 && x < w - 1 - Radius &&
          y < ht - 1 - Radius))
      continue;
    const Sample patch(x, y);
    const int n = std::min(span, patch.x - Radius - 1);
    if (n < 6) continue;
    Correlation match(n, exact);
    Corr ref[Side], row[Width + Side];
    for (int j = 0; j < Side; j++) {
      patch.line(a, j, 0, w, Side, ref);
      patch.line(b, j, n, w, n + Side, row);
      match.add(ref, row);
    }
    vals[i] = match.read(offset);
  }
  return results;
}
}  // namespace
PYBIND11_MODULE(_stereo_patch, m) {
  m.def("disparities", &disparities, py::arg("left").noconvert(),
        py::arg("right").noconvert(), py::arg("points").noconvert(),
        py::arg("span"), py::arg("offset"), py::arg("interpolate"));
}
