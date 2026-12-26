// Fixed-size row operations around the original NumPy matrix and vector kernels.
// The original 12-element reduction order matters for exact float32 parity.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
using Matrix = py::array_t<float, py::array::c_style>;
constexpr int candidates = 12, inputs = 44, outputs = candidates + 2;
constexpr int max_rays = 1024 * 768;

void check(bool condition, const char* what) {
  if (!condition) throw std::invalid_argument(what);
}

int count(const Matrix& samples) {
  check(samples.ndim() == 2 && samples.shape(1) == inputs &&
        samples.shape(0) <= max_rays, "completion shape");
  return static_cast<int>(samples.shape(0));
}

Matrix normalize(const Matrix& samples, const Matrix& centre, const Matrix& spread) {
  const int n = count(samples);
  check(centre.ndim() == 1 && centre.size() == inputs && spread.ndim() == 1 &&
        spread.size() == inputs, "normalization shape");
  for (int j = 0; j < inputs; ++j) {
    check(std::abs(centre.data()[j]) <= 1e4f && spread.data()[j] >= 1e-5f &&
          spread.data()[j] <= 1e4f, "normalization values");
  }
  Matrix z({n, inputs});
  for (int i = 0; i < n; ++i) {
    const float* row = samples.data() + inputs * i;
    check(row[candidates] == 1, "previous pixel unavailable");
    float* dst = z.mutable_data() + inputs * i;
    for (int j = 0; j < inputs; ++j) {
      check(std::isfinite(row[j]), "nonfinite candidate");
      const float x = j > 0 && j < candidates ? row[j] - row[0] : row[j];
      dst[j] = std::clamp((x - centre.data()[j]) / spread.data()[j], -6.0f, 6.0f);
    }
  }
  return z;
}

Matrix shifted(const Matrix& samples, const Matrix& raw) {
  const int n = count(samples);
  check(raw.ndim() == 2 && raw.shape(0) == n && raw.shape(1) == outputs,
        "network shape");
  Matrix logits({n, candidates});
  for (int i = 0; i < n; ++i) {
    const float* valid = samples.data() + inputs * i + candidates;
    const float* src = raw.data() + outputs * i;
    float* dst = logits.mutable_data() + candidates * i;
    float peak = -10000;
    for (int j = 0; j < candidates; ++j) {
      dst[j] = valid[j] > 0 ? std::clamp(src[j], -40.0f, 40.0f) : -10000;
      peak = std::max(peak, dst[j]);
    }
    for (int j = 0; j < candidates; ++j) dst[j] -= peak;
  }
  return logits;
}

float sum(const float* e) {
  // For twelve contiguous floats NumPy forms eight partial sums, uses
  // a balanced reduction for the first eight and then adds the tail.
  float s = ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]));
  for (int j = 8; j < candidates; ++j) s += e[j];
  return s;
}

Matrix blend(const Matrix& samples, const Matrix& exponentials, const Matrix& correction) {
  const int n = count(samples);
  check(exponentials.ndim() == 2 && exponentials.shape(0) == n &&
        exponentials.shape(1) == candidates && correction.ndim() == 1 &&
        correction.size() == n, "mixture shape");
  Matrix result(n);
  for (int i = 0; i < n; ++i) {
    const float* x = samples.data() + inputs * i;
    const float* e = exponentials.data() + candidates * i;
    const float denominator = sum(e);
    check(denominator >= 1 && denominator <= candidates, "invalid mixture");
    float terms[candidates];
    for (int j = 0; j < candidates; ++j) terms[j] = (e[j] / denominator) * x[j];
    const float value = sum(terms) + correction.data()[i];
    check(std::isfinite(value), "nonfinite mixture");
    result.mutable_data()[i] = std::clamp(value, 0.0f, 255.0f);
  }
  return result;
}
}  // namespace

PYBIND11_MODULE(_completion_cpu, m) {
  using py::arg;
  m.def("normalize", &normalize, arg("samples").noconvert(), arg("centre").noconvert(),
        arg("spread").noconvert());
  m.def("shifted", &shifted, arg("samples").noconvert(), arg("raw").noconvert());
  m.def("blend", &blend, arg("samples").noconvert(), arg("exp").noconvert(),
        arg("correction").noconvert());
}
