// Observation-only path. Precision and accumulation order follow the Python
// reader.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace py = pybind11;
namespace {
constexpr int Rows = 48, Columns = 52, Cells = Rows * Columns;
constexpr int Plans = 7, Steps = 20, Sides = 2, Features = 50;

void require(bool ok, const char *why) {
  if (!ok)
    throw std::invalid_argument(why);
}

template <class T>
auto check(py::handle v, std::initializer_list<py::ssize_t> shape) {
  using Array = py::array_t<T, py::array::c_style>;
  require(Array::check_(v), "wrong input type or layout");
  auto a = py::reinterpret_borrow<Array>(v);
  require(a.ndim() == static_cast<py::ssize_t>(shape.size()) &&
              reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) == 0,
          "rank or alignment");
  int i = 0;
  for (auto n : shape)
    require(a.shape(i++) == n, "wrong input shape");
  return a;
}

auto bounded(py::handle v, std::initializer_list<py::ssize_t> shape,
             float limit) {
  auto a = check<float>(v, shape);
  for (py::ssize_t i = 0; i < a.size(); ++i)
    require(std::abs(a.data()[i]) <= limit, "invalid input range");
  return a;
}

py::array_t<std::uint8_t> colors(py::handle frames) {
  auto video = check<std::uint8_t>(frames, {4, 60, 96, 3});
  py::array_t<std::uint8_t> output({4, 15, 24, 3});
  auto *out = output.mutable_data();
  const auto *src = video.data();
  for (int row = 0; row < 4 * 15; ++row) {
    for (int col = 0; col < 24; ++col) {
      int sum[3] = {};
      for (int y = 0; y < 4; ++y) {
        const auto *p = src + 3 * ((4 * row + y) * 96 + 4 * col);
        for (int x = 0; x < 4; ++x)
          for (int channel = 0; channel < 3; ++channel)
            sum[channel] += p[3 * x + channel];
      }
      // Round half to even without depending on process rounding mode.
      for (int value : sum) {
        int q = value / 16;
        *out++ = static_cast<std::uint8_t>(
            q + (value % 16 > 8 || (value % 16 == 8 && q % 2)));
      }
    }
  }
  return output;
}

struct Sample {
  float value, weight;
};

Sample sample(const float *grid, float x, float y) {
  // Index arithmetic is float32 in the original suspension sampler.
  // Wheel-track sampling uses a different convention with double coordinates.
  const float col = (x - 0.50f) / 0.05f - 0.5f;
  const float row = (y + 1.20f) / 0.05f - 0.5f;
  if (col <= -1 || col >= Columns || row <= -1 || row >= Rows)
    return {};
  const int i = static_cast<int>(std::floor(col));
  const int j = static_cast<int>(std::floor(row));
  const double dx = static_cast<double>(col) - i;
  const double dy = static_cast<double>(row) - j;
  double total = 0, height = 0;
  for (int a = 0; a < 2; ++a) {
    if (i + a < 0 || i + a >= Columns)
      continue;
    for (int b = 0; b < 2; ++b) {
      if (j + b < 0 || j + b >= Rows)
        continue;
      const int at = (j + b) * Columns + i + a;
      const double mass =
          (a ? dx : 1 - dx) * (b ? dy : 1 - dy) * grid[Cells + at];
      total += mass;
      height += mass * grid[at];
    }
  }
  if (total < 0.15)
    return {};
  const float h = static_cast<float>(height / total),
              w = static_cast<float>(std::min(1., total));
  return {std::clamp(h * 10.f, -2.f, 2.f) * std::min(1.f, 3.f * w), w};
}

py::tuple evidence(py::handle field, py::handle offsets, py::handle transforms,
                   py::handle plans, py::handle velocity) {
  auto f = check<float>(field, {2, Rows, Columns});
  auto o = bounded(offsets, {2, 3, 7, 2}, 2.f);
  auto m = bounded(transforms, {Plans, Steps, 5}, 10.f);
  auto p = bounded(plans, {Plans, Steps, 2}, 1.2f);
  auto v = bounded(velocity, {Plans, Steps, 3}, 10.f);
  const auto *grid = f.data();
  for (int i = 0; i < Cells; ++i) {
    require(std::abs(grid[i]) <= 0.25f && grid[Cells + i] >= 0 &&
                grid[Cells + i] <= 1,
            "invalid terrain grid");
  }
  py::array_t<float> timeline({Plans, Steps, Sides, Features});
  py::array_t<float> link(Plans), support(Plans);
  auto *out = timeline.mutable_data();
  for (int n = 0; n < Plans; ++n) {
    float peak = 0;
    std::array<double, 2> present{};
    std::array<int, 2> band{};
    for (int step = 0; step < Steps; ++step) {
      int idx = n * Steps + step;
      const auto *pose = m.data() + 5 * idx;
      const auto *speeds = v.data() + 3 * idx;
      const auto *commands = p.data() + 2 * idx;
      const float x = pose[0], y = pose[1], angle = pose[2], c = pose[3],
                  s = pose[4];
      require(std::abs(c * c + s * s - 1) < 1.e-5f, "invalid rotation");
      for (int side = 0; side < 2; ++side) {
        const float sign = side == 0 ? 1.f : -1.f;
        int visible = 0;
        bool in_range = false;
        float first = 0, second = 0, third = 0;
        for (int i = 0; i < 3; ++i) {
          for (int j = 0; j < 7; ++j) {
            const auto *uv = o.data() + 2 * ((side * 3 + i) * 7 + j);
            const float px = x + c * uv[0] - s * uv[1];
            const float py = y + s * uv[0] + c * uv[1];
            const Sample z = sample(grid, px, py);
            *out++ = z.value;
            *out++ = z.weight;
            if (i == 1 && j == 2)
              in_range = px >= .82f && px <= 1.62f;
            if (j >= 1 && j <= 5 && z.weight > 0)
              ++visible;
            if (j >= 1 && j <= 3) {
              float next = std::max(0.f, z.value);
              if (next > first)
                std::swap(first, next);
              if (next > second)
                std::swap(second, next);
              third = std::max(third, next);
            }
          }
        }
        if (in_range) {
          ++band[side];
          present[side] += visible / 15.;
        }
        peak = std::max(peak, third);
        *out++ = commands[side];
        *out++ = commands[1 - side];
        *out++ = speeds[0];
        *out++ = speeds[1] * sign;
        *out++ = speeds[2] * sign;
        *out++ = x;
        *out++ = y * sign;
        *out++ = angle * sign;
      }
    }
    link.mutable_data()[n] = peak;
    support.mutable_data()[n] = static_cast<float>(std::min(
        present[0] / std::max(1, band[0]), present[1] / std::max(1, band[1])));
  }
  return py::make_tuple(timeline, link, support);
}
} // namespace

PYBIND11_MODULE(_future_inputs, m) {
  m.def("colors", &colors);
  m.def("evidence", &evidence);
}
