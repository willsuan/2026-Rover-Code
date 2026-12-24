#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#if defined(RESPONSE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#elif defined(RESPONSE_CBLAS)
#include <cblas.h>
#endif

namespace camera_response {
inline void require(bool condition, const char *what) {
  if (!condition) throw std::invalid_argument(what);
}

#if defined(RESPONSE_ACCELERATE)
inline constexpr auto Backend = "accelerate";
#elif defined(RESPONSE_CBLAS)
inline constexpr auto Backend = "cblas";
#else
inline constexpr auto Backend = "builtin";
#endif

using Buffer = std::vector<float>;

template <typename T>
inline void finite(const T &v, float bound) {
  for (float x : v)
    require(std::isfinite(x) && std::abs(x) <= bound, "invalid numeric value");
}

// Store [input, output] for a contiguous, vectorizable inner loop. Keep
// packed weights independent of the caller and reuse them across queries.
template <int In, int Out>
struct Layer {
  std::array<float, In * Out> weight{};
  std::array<float, Out> bias{};

  void validate() const {
    finite(weight, 100.f);
    finite(bias, 100.f);
  }

  void apply(int count, const float *x, float *y) const {
#if defined(RESPONSE_ACCELERATE) || defined(RESPONSE_CBLAS)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, Out, In, 1.f,
                x, In, weight.data(), Out, 0.f, y, Out);
    for (int i = 0; i < count; ++i)
      for (int j = 0; j < Out; ++j) y[i * Out + j] += bias[j];
#else
    // Reuse each weight for four examples. A short tail includes the case
    // of a single pair of reflected histories.
    int i = 0;
    for (; i + 4 <= count; i += 4) {
      std::array<float, 4 * Out> tile{};
      for (int k = 0; k < In; ++k) {
        for (int j = 0; j < Out; ++j) {
          const float w = weight[k * Out + j];
          for (int t = 0; t < 4; ++t) tile[t * Out + j] += w * x[(i + t) * In + k];
        }
      }
      for (int t = 0; t < 4; ++t)
        for (int j = 0; j < Out; ++j)
          y[(i + t) * Out + j] = tile[t * Out + j] + bias[j];
    }
    for (; i < count; ++i) {
      std::array<float, Out> a{};
      for (int k = 0; k < In; ++k)
        for (int j = 0; j < Out; ++j) a[j] += x[i * In + k] * weight[k * Out + j];
      for (int j = 0; j < Out; ++j) y[i * Out + j] = a[j] + bias[j];
    }
#endif
  }
};
}  // namespace camera_response
