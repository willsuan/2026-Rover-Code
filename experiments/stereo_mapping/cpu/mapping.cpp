// Optional single-process CPU kernels for the frozen 24-input temporal model.
// Borrowed NumPy arrays stay under the GIL. No recording or runtime I/O here.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#ifdef MAPPING_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
using Image = py::array_t<std::uint8_t, py::array::c_style>;
using Array = py::array_t<float, py::array::c_style>;
using Index = py::array_t<py::ssize_t, py::array::c_style>;
constexpr int inputs = 24;
constexpr int hidden = 32;
constexpr int outputs = 10;
constexpr int max_width = 1024, max_height = 768;

void check(bool ok, const char* error) {
  if (!ok) throw std::invalid_argument(error);
}

struct View {
  int h, w;
  float f, cx, cy, fb;
  const float* p;

  View(const Array& depth, const Array& pose, const Array& intrinsics) {
    check(depth.ndim() == 2 && depth.shape(0) >= 80 &&
          depth.shape(0) <= max_height && depth.shape(1) >= 128 &&
          depth.shape(1) <= max_width, "image extent");
    h = static_cast<int>(depth.shape(0));
    w = static_cast<int>(depth.shape(1));
    check(pose.ndim() == 2 && pose.shape(0) == 3 && pose.shape(1) == 4 &&
          intrinsics.ndim() == 1 && intrinsics.size() == 4, "projection shape");
    p = pose.data();
    for (int j = 0; j < 12; ++j) check(std::abs(p[j]) < 1e5f, "projection range");
    f = intrinsics.data()[0];
    cx = intrinsics.data()[1];
    cy = intrinsics.data()[2];
    fb = intrinsics.data()[3];
    check(f > 10 && f < 10000 && cx >= 0 && cx < w && cy >= 0 && cy < h &&
          fb > 0.1f && fb < 20000, "calibration");
  }

  void raster(const py::array& a) const {
    check(a.ndim() == 2 && a.shape(0) == h && a.shape(1) == w, "raster shape");
  }
};

struct Hit {
  int base;
  float a, b, d, weight;

  template <class F>
  void visit(int w, F apply) const {
    apply(base, (1 - a) * (1 - b));
    apply(base + 1, a * (1 - b));
    apply(base + w, (1 - a) * b);
    apply(base + w + 1, a * b);
  }
};

py::tuple project(const Array& depth, const Array& weight, const Array& pose,
                  const Array& intrinsics) {
  const View c(depth, pose, intrinsics);
  c.raster(weight);
  const int n = c.h * c.w;
  std::vector<Hit> points;
  points.reserve(n);
  std::vector<float> nearest(n);
  const float* p = c.p;
  for (int j = 0; j < c.h; ++j) {
    const float y = j - c.cy;
    for (int i = 0; i < c.w; ++i) {
      const int k = j * c.w + i;
      const float d = depth.data()[k], mass = weight.data()[k];
      if (mass == 0 && d == 0) continue;
      check(d > 0 && d < 1e5f && mass > 0 && mass < 1e5f, "depth support");
      const float x = i - c.cx, rho = d / c.fb;
      auto q = [&](int o) {
        return p[o] * x + p[o + 1] * y + c.f * (p[o + 2] + rho * p[o + 3]);
      };
      const float scale = q(8) / c.f;
      if (scale <= 0.15f) continue;
      const float inverse = 1.0f / scale;
      const float u = q(0) * inverse + c.cx, v = q(4) * inverse + c.cy;
      if (!(u >= 0 && v >= 0 && u < c.w - 1 && v < c.h - 1)) continue;
      const int a = static_cast<int>(u), b = static_cast<int>(v);
      const Hit hit{b * c.w + a, u - a, v - b, d * inverse, mass};
      points.push_back(hit);
      hit.visit(c.w, [&](int cell, float area) {
        if (area >= 0.04f) nearest[cell] = std::max(nearest[cell], hit.d);
      });
    }
  }
  // Match float32 products and double accumulation in NumPy's bincount.
  struct Cell { double sum = 0, total = 0; };
  std::vector<Cell> cells(n);
  // Visit the four corners in the same order as the concatenated reference
  // indices, including when many different samples occupy the same cell.
  for (int corner = 0; corner < 4; ++corner) {
    const int delta = (corner & 1) + (corner >> 1) * c.w;
    for (const Hit& hit : points) {
      const int cell = hit.base + delta;
      if (nearest[cell] <= 0 || hit.d < nearest[cell] - 1.5f) continue;
      const float area = ((corner & 1) ? hit.a : 1 - hit.a) *
                         ((corner & 2) ? hit.b : 1 - hit.b);
      const float w = area * hit.weight;
      cells[cell].sum += w * hit.d;
      cells[cell].total += w;
    }
  }
  Array d({c.h, c.w}), w({c.h, c.w});
  for (int k = 0; k < n; ++k) {
    const float mass = static_cast<float>(cells[k].total);
    const bool ok = mass >= 0.03f;
    d.mutable_data()[k] = ok ? static_cast<float>(cells[k].sum) / mass : 0;
    w.mutable_data()[k] = ok ? mass : 0;
  }
  return py::make_tuple(d, w);
}

// OpenCV INTER_LINEAR quantizes pixel coordinates on a 1/32 grid. Integer
// products below retain every bit of the bilinear grayscale interpolation.
float sample(const std::uint8_t* image, int width, float x, float y) {
  const int u = static_cast<int>(std::nearbyint(x * 32));
  const int v = static_cast<int>(std::nearbyint(y * 32));
  const int a = u & 31, b = v & 31;
  const auto* row = image + (v >> 5) * width + (u >> 5);
  const int top = (32 - a) * row[0] + (a ? a * row[1] : 0);
  if (b == 0) return top * (1.0f / 32);
  row += width;
  const int bottom = (32 - a) * row[0] + (a ? a * row[1] : 0);
  return ((32 - b) * top + b * bottom) * (1.0f / 1024);
}

template <class T>
float horizontal(const T* row, int width, float x) {
  const int u = std::clamp(static_cast<int>(std::nearbyint(x * 32)), 0, (width - 1) * 32);
  const int i = u >> 5;
  const float b = (u & 31) * (1.0f / 32);
  return row[i] * (1 - b) + row[std::min(i + 1, width - 1)] * b;
}

constexpr int pairs = 6;
using Costs = std::array<float, 2 * pairs>;

int reflect(int i, int n) {
  return i < 0 ? -i : (i >= n ? 2 * n - i - 2 : i);
}

// Accumulate the masked patch statistics as two short separable box filters.
// Sums are exact multiples of 1/1024 and at most 25 * 40 in magnitude.
void aggregate(const std::vector<Costs>& costs, int w, int h,
               const Index& indices, Array& features) {
  std::vector<Costs> rows(w * h, Costs{});
  for (int y = 0; y < h; ++y) {
    const Costs* line = costs.data() + y * w;
    for (int x = 0; x < w; ++x) {
      auto& out = rows[y * w + x];
      for (int offset = -2; offset <= 2; ++offset) {
        const auto& a = line[reflect(x + offset, w)];
        for (int s = 0; s < 2 * pairs; ++s) out[s] += a[s];
      }
    }
  }
  for (py::ssize_t i = 0; i < indices.size(); ++i) {
    const int k = static_cast<int>(indices.data()[i]);
    const int y = k / w, x = k % w;
    Costs sum{};
    for (int offset = -2; offset <= 2; ++offset) {
      const auto& a = rows[reflect(y + offset, h) * w + x];
      for (int s = 0; s < 2 * pairs; ++s) sum[s] += a[s];
    }
    float* dst = features.mutable_data() + inputs * i + 18;
    for (int s = 0; s < pairs; ++s) {
      const float support = sum[s + pairs] / 25.0f;
      dst[s] = support > 0.1f ? (sum[s] / 25.0f) / support : 20.0f;
    }
  }
}

py::tuple describe(const Image& current, const Image& old_left, const Image& old_right,
                   const Array& depth, const Array& weight, const Array& mean,
                   const Array& texture, const Array& spread, const Array& pose,
                   const Array& intrinsics) {
  const View c(depth, pose, intrinsics);
  c.raster(current);
  c.raster(old_left);
  c.raster(old_right);
  c.raster(weight);
  c.raster(mean);
  c.raster(texture);
  c.raster(spread);
  const int w = c.w, h = c.h;
  int n = 0;
  for (int i = 0; i < w * h; ++i) {
    const float d = depth.data()[i], mass = weight.data()[i];
    if (d == 0 && mass == 0) continue;
    check(d > 0 && d < 1e5f && mass > 0 && mass < 1e5f, "feature depth");
    n += (i % w + d < w - 1);
  }
  Index indices(n);
  Array features({n, inputs});
  std::vector<Costs> costs(w * h, Costs{});
  const float* p = c.p;
  int row = 0;
  for (int y = 0; y < h; ++y) {
    const auto* now = current.data() + y * w;
    for (int x = 0; x < w; ++x) {
      const int k = y * w + x;
      const float d = depth.data()[k], u = x + d;
      if (d <= 0 || u >= w - 1) continue;
      indices.mutable_data()[row] = k;
      auto* out = features.mutable_data() + inputs * row++;
      const float phase = (d - std::floor(d)) * 6.283185307179586f;
      const float centre = horizontal(now, w, u);
      out[0] = centre;
      out[1] = static_cast<float>(x);
      out[2] = static_cast<float>(y);
      out[3] = d;
      out[4] = weight.data()[k];
      out[5] = std::sin(phase);
      out[6] = std::cos(phase);
      out[7] = horizontal(now, w, u - 1) - centre;
      out[8] = horizontal(now, w, u + 1) - centre;
      out[9] = horizontal(y ? now - w : now, w, u) - centre;
      out[10] = horizontal(y + 1 < h ? now + w : now, w, u) - centre;
      out[11] = horizontal(mean.data() + y * w, w, u) - centre;
      out[12] = horizontal(texture.data() + y * w, w, u);
      out[13] = spread.data()[k];
      out[14] = out[15] = out[16] = out[17] = 0;
      const float a = x - c.cx, b = y - c.cy;
      const float q0 = p[0] * a + p[1] * b + p[2];
      const float q1 = p[4] * a + p[5] * b + p[6];
      const float q2 = p[8] * a + p[9] * b + p[10];
      for (int shift = -1; shift <= 1; ++shift) {
        const float ray = d + shift;
        const float z = q2 + p[11] * ray;
        if (ray <= 0 || z <= 0.15f * c.f || u + shift < 0 || u + shift >= w - 1) continue;
        const float scale = c.f / z;
        const float v = (q1 + p[7] * ray) * scale + c.cy;
        if (!(v >= 0 && v < h - 1)) continue;
        const float left_x = (q0 + p[3] * ray) * scale + c.cx;
        const float intensity = centre + (shift == 0 ? 0 : out[shift < 0 ? 7 : 8]);
        for (int side = 0; side < 2; ++side) {
          const float px = side ? left_x - ray * scale : left_x;
          if (!(px >= 0 && px < w - 1)) continue;
          const float value = sample(side ? old_right.data() : old_left.data(), w, px, v);
          const int channel = (shift + 1) * 2 + side;
          costs[k][channel] = std::min(std::abs(value - intensity), 40.0f);
          costs[k][channel + pairs] = 1;
          if (shift == 0) {
            out[14 + side] = value - centre;
            out[16 + side] = 1;
          }
        }
      }
    }
  }
  aggregate(costs, w, h, indices, features);
  return py::make_tuple(indices, features);
}

template <int In, int Out>
void affine(int n, const float* src, const float* weight, float* dst,
            bool relu, bool accelerated) {
  const float* bias = weight + In * Out;
#ifdef MAPPING_ACCELERATE
  if (accelerated) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, Out, In,
                1.0f, src, In, weight, Out, 0.0f, dst, Out);
  } else
#else
  check(!accelerated, "Accelerate unavailable");
#endif
  {
    // Contiguous output channels allow ordinary compilers to vectorize each
    // independent product without reassociating the reduction along In.
    for (int i = 0; i < n; ++i) {
      alignas(64) float row[Out]{};
      for (int k = 0; k < In; ++k) {
        const float a = src[i * In + k];
        for (int j = 0; j < Out; ++j) row[j] += a * weight[k * Out + j];
      }
      std::copy_n(row, Out, dst + i * Out);
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < Out; ++j) {
      float& a = dst[i * Out + j];
      a += bias[j];
      if (relu) a = std::max(a, 0.0f);
    }
  }
}

py::tuple estimate(const Array& features, const Array& params, bool accelerated) {
  constexpr int length = 2 * inputs + (inputs + 1) * hidden +
                         (hidden + 1) * hidden + (hidden + 1) * outputs;
  constexpr int tile = 1024;
  check(features.ndim() == 2 && features.shape(1) == inputs &&
        features.shape(0) <= max_width * max_height, "model input shape");
  check(params.ndim() == 1 && params.size() == length, "model parameter shape");
  const int total = static_cast<int>(features.shape(0));
  const float* centre = params.data();
  const float* spread = centre + inputs;
  const float* first = spread + inputs;
  const float* second = first + (inputs + 1) * hidden;
  const float* last = second + (hidden + 1) * hidden;
  for (int j = 0; j < length; ++j) check(std::abs(centre[j]) <= 1e4f, "model value");
  for (int j = 0; j < inputs; ++j) check(spread[j] >= 1e-5f, "model scale");
  std::vector<float> a(tile * hidden), b(tile * hidden);
  Array mean(total), scale(total);
  constexpr int taps[] = {7, 8, 9, 10, 11, 14, 15};
  for (int start = 0; start < total; start += tile) {
    const int n = std::min(tile, total - start);
    const float* rows = features.data() + start * inputs;
    for (int i = 0; i < n * inputs; ++i) check(std::abs(rows[i]) < 1e6f, "model input value");
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < inputs; ++j) {
        const int p = i * inputs + j;
        a[p] = std::clamp((rows[p] - centre[j]) / spread[j], -6.0f, 6.0f);
      }
    }
    affine<inputs, hidden>(n, a.data(), first, b.data(), true, accelerated);
    affine<hidden, hidden>(n, b.data(), second, a.data(), true, accelerated);
    affine<hidden, outputs>(n, a.data(), last, b.data(), false, accelerated);
    const int exponentials = 9 * n;
    for (int i = 0; i < n; ++i) {
      const float* src = b.data() + i * outputs;
      float* dst = a.data() + 9 * i;
      const float max_logit = *std::max_element(src, src + 8);
      for (int j = 0; j < 8; ++j) dst[j] = src[j] - max_logit;
      dst[8] = std::clamp(1.8f + src[9], -0.7f, 4.3f);
      a[exponentials + i] = src[8];
    }
#ifdef MAPPING_ACCELERATE
    if (accelerated) {
      vvexpf(b.data(), a.data(), &exponentials);
      vvtanhf(b.data() + exponentials, a.data() + exponentials, &n);
    } else
#endif
    {
      for (int j = 0; j < exponentials; ++j) b[j] = std::exp(a[j]);
      for (int j = exponentials; j < 10 * n; ++j) b[j] = std::tanh(a[j]);
    }
    for (int i = 0; i < n; ++i) {
      const float* x = rows + i * inputs;
      const float* p = b.data() + i * 9;
      const float normalizer = ((p[0] + p[1]) + (p[2] + p[3])) +
                               ((p[4] + p[5]) + (p[6] + p[7]));
      float residual = 12 * b[exponentials + i];
      for (int j = 0; j < 7; ++j) residual += p[j + 1] / normalizer * x[taps[j]];
      mean.mutable_data()[start + i] = std::clamp(x[0] + residual, 0.0f, 255.0f);
      scale.mutable_data()[start + i] = p[8];
    }
  }
  return py::make_tuple(mean, scale);
}
}  // namespace

PYBIND11_MODULE(_mapping_cpu, m) {
  using py::arg;
#ifdef MAPPING_ACCELERATE
  m.attr("accelerate") = true;
#else
  m.attr("accelerate") = false;
#endif
  m.def("project", &project, arg("depth").noconvert(), arg("weight").noconvert(),
        arg("pose").noconvert(), arg("intrinsics").noconvert());
  m.def("describe", &describe, arg("current").noconvert(), arg("old_left").noconvert(),
        arg("old_right").noconvert(), arg("depth").noconvert(), arg("weight").noconvert(),
        arg("mean").noconvert(), arg("texture").noconvert(), arg("spread").noconvert(),
        arg("pose").noconvert(), arg("intrinsics").noconvert());
  m.def("estimate", &estimate, arg("features").noconvert(), arg("parameters").noconvert(),
        arg("accelerated").noconvert());
}
