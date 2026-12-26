// Offline visibility along a requested ray, using estimated source cameras only.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
namespace {
using Array = py::array_t<float, py::array::c_style>;
using Index = py::array_t<std::int32_t, py::array::c_style>;
constexpr int columns = 24;
constexpr std::array<float, 6> fractions{0.17f, 0.33f, 0.50f, 0.68f, 0.82f,
                                         0.93f};

void require(bool ok, const char* issue) {
  if (!ok) throw std::invalid_argument(issue);
}

float ratio(float a, float b) { return b > 0 ? a / b : 0.0f; }
float tolerance(float prediction) {
  return std::clamp(prediction * 0.018f, 0.35f, 0.90f);
}

struct Frame {
  int height, width;
  float f, cx, cy, fb;
  const float *disparity, *mass;

  bool project(float x, float y, float z, float& u, float& v) const {
    if (z < 0.15f) return false;
    float scale = f / z;
    u = cx + scale * x;
    v = cy + scale * y;
    return u >= 0 && v >= 0 && u < width - 1 && v < height - 1;
  }

  int nearest(float u, float v) const {
    return static_cast<int>(v + 0.5f) * width + static_cast<int>(u + 0.5f);
  }
};

// Obtain a local plane only away from holes and sharp silhouette jumps.
struct Patch {
  float value, weight, dx = 0, dy = 0;
  bool smooth = false;

  Patch(const Frame& image, float u, float v) {
    const int j = image.nearest(u, v);
    value = image.disparity[j];
    weight = image.mass[j];
    if (weight <= 0) return;
    int x = static_cast<int>(u), y = static_cast<int>(v);
    const float* p = image.disparity + y * image.width + x;
    float a = p[0], b = p[1], c = p[image.width], d = p[image.width + 1];
    float lo = std::min(std::min(a, b), std::min(c, d));
    float hi = std::max(std::max(a, b), std::max(c, d));
    if (lo <= 0 || hi - lo > 1.4f) return;
    float fx = u - x, fy = v - y;
    float top = a + fx * (b - a), bottom = c + fx * (d - c);
    value = top + fy * (bottom - top);
    dx = (1 - fy) * (b - a) + fy * (d - c);
    dy = bottom - top;
    smooth = true;
  }
};

struct Path {
  float open = 0, valid = 0, blocked = 0, same = 0, weight = 0;

  void add(const Frame& image, float x, float y, float z) {
    float u, v;
    if (!image.project(x, y, z, u, v)) return;
    const int k = image.nearest(u, v);
    float confidence = image.mass[k];
    if (!(confidence > 0)) return;
    valid++;
    float predicted = image.fb / z;
    float residual = image.disparity[k] - predicted;
    float cutoff = tolerance(predicted);
    if (residual < -cutoff) {
      open++;
      weight += confidence;
    } else if (residual > cutoff) {
      blocked++;
    } else {
      same++;
    }
  }
};

struct Endpoint {
  float inside = 0, valid = 0, support = 0, clear = 0, hidden = 0;
  float abs_error = 0, mean = 0, confidence = 0, stable = 0, peak_cos = -1;
  float norm = 0, gradient = 0, peak = 0, precision = 0, spread = 0;
  float weak = 0, strongest = 0;

  void add(const Frame& image, float a, float b, float c, float x, float y,
           float z, float d) {
    float u, v;
    if (!image.project(x, y, z, u, v)) return;
    inside++;
    const Patch sample(image, u, v);
    if (sample.weight <= 0) return;
    valid++;
    const float predicted = image.fb / z;
    const float error = sample.value - predicted, gate = tolerance(predicted);
    abs_error += std::min(3.0f, std::abs(error));
    mean += std::clamp(error, -3.0f, 3.0f);
    if (error < -gate) {
      clear++;
    } else if (error > gate) {
      hidden++;
    } else {
      support++;
      confidence += sample.weight;
      const float cosine = (a * x + b * y + c * z) /
                           std::sqrt((a * a + b * b + c * c) *
                                     (x * x + y * y + z * z));
      peak_cos = std::max(peak_cos, cosine);
    }
    if (!sample.smooth || std::abs(error) > 1.5f) return;
    stable++;
    // d_s(q) = fB / (c fB / q + t_z). The sampled disparity also moves
    // with q through the image, hence the two spatial derivative terms.
    float scale = predicted / (d * d);
    float du = image.f * scale * ((x / z) * c - a);
    float dv = image.f * scale * ((y / z) * c - b);
    float slope = sample.dx * du + sample.dy * dv;
    float jac = c * predicted * scale - slope;
    float taper = error / 0.38f;
    float w = sample.weight / (1.0f + taper * taper);
    // Avoid a single sharp slope dominating the bounded update.
    float inverse = 1.0f / (1.0f + 4.0f * slope * slope + jac * jac);
    float weighted = w * inverse;
    precision += weighted * jac * jac;
    gradient += weighted * jac * error;
    norm += weighted;
    spread += weighted * error * error;
    peak = std::max(peak, weighted * jac * jac);
    weak += weighted * std::abs(jac);
    strongest = std::max(strongest, std::abs(jac));
  }
};

Array trace(const Array& transforms, const Array& calibration, const Array& depth,
            const Array& weight, const Index& indices, const Array& prediction) {
  require(transforms.ndim() == 3 && transforms.shape(0) > 0 &&
              transforms.shape(0) <= 120 && transforms.shape(1) == 3 &&
              transforms.shape(2) == 4,
          "camera transforms");
  int views = static_cast<int>(transforms.shape(0));
  for (py::ssize_t i = 0; i < transforms.size(); ++i)
    require(std::abs(transforms.data()[i]) < 1000, "transform range");
  for (int t = 0; t < views; ++t) {
    const float* p = transforms.data() + 12 * t;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j <= i; ++j) {
        float dot = 0;
        for (int k = 0; k < 3; ++k) dot += p[4 * i + k] * p[4 * j + k];
        require(std::abs(dot - (i == j ? 1 : 0)) <= 2e-4f, "invalid rotation");
      }
    }
    float det = p[0] * (p[5] * p[10] - p[6] * p[9]) +
                p[1] * (p[6] * p[8] - p[4] * p[10]) +
                p[2] * (p[4] * p[9] - p[5] * p[8]);
    require(det > 0.999f, "reflected rotation");
  }
  require(calibration.ndim() == 1 && calibration.size() == 4, "camera intrinsics");
  require(depth.ndim() == 3 && depth.shape(0) == views &&
              depth.shape(1) >= 8 && depth.shape(1) <= 768 &&
              depth.shape(2) >= 8 && depth.shape(2) <= 1024 &&
              weight.ndim() == 3 && weight.shape(0) == views &&
              weight.shape(1) == depth.shape(1) && weight.shape(2) == depth.shape(2),
          "measurement stack");
  int h = static_cast<int>(depth.shape(1)), w = static_cast<int>(depth.shape(2));
  const float* k = calibration.data();
  require(k[0] > 1 && k[0] < 10000 && k[1] >= 0 && k[1] < w &&
              k[2] >= 0 && k[2] < h && k[3] > 0.1f && k[3] < 10000,
          "calibration range");
  for (py::ssize_t i = 0; i < depth.size(); ++i) {
    float value = depth.data()[i], mass = weight.data()[i];
    require(value >= 0 && value < 1e4f && mass >= 0 && mass <= 1 &&
                (value > 0) == (mass > 0),
            "depth support");
  }
  require(indices.ndim() == 1 && indices.size() <= h * w &&
              prediction.ndim() == 1 && prediction.size() == indices.size(),
          "ray layout");
  const int count = static_cast<int>(indices.size());
  Array output({count, columns});
  for (int i = 0; i < count; ++i) {
    const int index = indices.data()[i];
    const float d = prediction.data()[i];
    require(index >= 0 && index < h * w &&
                (i == 0 || indices.data()[i - 1] < index) &&
                d >= 0.1f && d < 1e4f,
            "ray range or ordering");
    float rx = (index % w - k[1]) / k[0], ry = (index / w - k[2]) / k[0];
    float distance = k[3] / d;
    Endpoint end;
    std::array<Path, fractions.size()> samples{};
    for (int j = 0; j < views; ++j) {
      Frame image{h, w, k[0], k[1], k[2], k[3], depth.data() + j * h * w,
                  weight.data() + j * h * w};
      const float* p = transforms.data() + j * 12;
      const float a = p[0] * rx + p[1] * ry + p[2];
      const float b = p[4] * rx + p[5] * ry + p[6];
      const float c = p[8] * rx + p[9] * ry + p[10];
      float x = a * distance, y = b * distance, z = c * distance;
      end.add(image, a, b, c, x + p[3], y + p[7], z + p[11], d);
      for (std::size_t l = 0; l < fractions.size(); ++l) {
        float r = fractions[l];
        samples[l].add(image, x * r + p[3], y * r + p[7], z * r + p[11]);
      }
    }
    float minimum = views, average = 0, unseen = 0, blocked = 0, same = 0;
    float last = 0;
    for (const auto& sample : samples) {
      minimum = std::min(minimum, sample.weight);
      average += sample.weight;
      if (sample.open == 0) unseen++;
      blocked = std::max(blocked, ratio(sample.blocked, sample.valid));
      same = std::max(same, sample.same);
      last = sample.weight;
    }
    const float adjustment =
        end.stable >= 3
            ? std::clamp(end.gradient / (end.precision + 0.04f), -2.5f, 2.5f)
            : 0.0f;
    const float out[] = {
        end.inside / views, ratio(end.valid, end.inside), ratio(end.support, end.valid),
        ratio(end.clear, end.valid), ratio(end.hidden, end.valid),
        ratio(end.abs_error, end.valid), ratio(end.mean, end.valid),
        end.confidence, end.peak_cos, ratio(end.stable, end.valid),
        end.precision, end.peak, ratio(end.weak, end.norm),
        std::sqrt(ratio(end.spread, end.norm)), end.strongest, end.norm,
        adjustment, end.stable, minimum, average / fractions.size(),
        unseen / fractions.size(), blocked, same, last};
    static_assert(sizeof(out) == columns * sizeof(float));
    std::copy_n(out, columns, output.mutable_data() + i * columns);
  }
  return output;
}
}  // namespace

PYBIND11_MODULE(_ray_visibility, m) {
  m.def("trace", &trace, py::arg("source_from_query").noconvert(),
        py::arg("camera").noconvert(), py::arg("depth").noconvert(),
        py::arg("weight").noconvert(), py::arg("indices").noconvert(),
        py::arg("prediction").noconvert());
}
