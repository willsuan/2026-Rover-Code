// Optional search loop for the offline planner. No map or controller state.
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
using Cell = std::pair<int, int>;
using Result = std::tuple<std::vector<Cell>, double, int>;
using Raster = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Entry = std::tuple<double, double, int>;
constexpr double inf = std::numeric_limits<double>::infinity();

Result solve(const Raster& weights, Cell root, Cell target) {
  if (weights.ndim() != 2 || weights.shape(0) < 3 || weights.shape(1) < 3 ||
      weights.size() > 16000000)
    throw std::invalid_argument("invalid raster shape");
  const int height = static_cast<int>(weights.shape(0));
  const int width = static_cast<int>(weights.shape(1));
  const int count = height * width;
  const auto index = [height, width](Cell c) {
    const auto [i, j] = c;
    if (i < 0 || i >= height || j < 0 || j >= width)
      throw std::invalid_argument("off_map");
    return i * width + j;
  };
  const int start = index(root);
  const int end = index(target);
  // Own this snapshot while the GIL is released.
  const std::vector<double> w(weights.data(), weights.data() + count);
  py::gil_scoped_release release;
  for (int i = 0; i < count; ++i) {
    if (!(w[i] >= 1.) || (w[i] != inf && w[i] > 1.e6))
      throw std::invalid_argument("invalid cell cost");
    if ((i < width || i >= count - width || i % width == 0 || i % width == width - 1) &&
        w[i] != inf)
      throw std::invalid_argument("map boundary must be blocked");
  }
  if (w[start] == inf || w[end] == inf) throw std::invalid_argument("blocked_endpoint");
  std::vector<double> best(count, inf);
  std::vector<int> parent(count, -1);
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
  best[start] = 0.;
  open.emplace(0., 0., start);
  int expanded = 0;
  const double diagonal = std::sqrt(2.);
  while (!open.empty()) {
    const auto [priority, d, cell] = open.top();
    open.pop();
    if (d > best[cell]) continue;
    ++expanded;
    if (cell == end) {
      std::vector<Cell> path;
      for (int p = end; p != -1; p = parent[p]) path.emplace_back(p / width, p % width);
      std::reverse(path.begin(), path.end());
      return {std::move(path), d, expanded};
    }
    const int i = cell / width;
    const int j = cell % width;
    for (int di = -1; di <= 1; ++di) {
      for (int dj = -1; dj <= 1; ++dj) {
        if (di == 0 && dj == 0) continue;
        const int n = cell + di * width + dj;
        const bool corner = di && dj;
        if (w[n] == inf || (corner && (w[cell + di * width] == inf || w[cell + dj] == inf)))
          continue;
        const double next = d + (w[cell] + w[n]) * (corner ? diagonal * .5 : .5);
        if (next + 1.e-10 >= best[n]) continue;
        parent[n] = cell;
        best[n] = next;
        const int a = std::abs(i + di - target.first);
        const int b = std::abs(j + dj - target.second);
        const double estimate = std::max(a, b) + (diagonal - 1.) * std::min(a, b);
        open.emplace(next + estimate, next, n);
      }
    }
  }
  throw std::invalid_argument("no_route");
}
}  // namespace

PYBIND11_MODULE(_rover_astar, module) {
  module.def("solve", &solve, "A* on a blocked-boundary cost raster");
}
