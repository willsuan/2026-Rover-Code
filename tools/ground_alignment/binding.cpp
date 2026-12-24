#include "registration.hpp"
#include "tiles.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <cstring>

namespace py = pybind11;
namespace {
using namespace ground_alignment;

template <typename T>
auto array(py::handle value, std::initializer_list<py::ssize_t> dims) {
  using A = py::array_t<T, py::array::c_style>;
  require(A::check_(value), "expected C-contiguous array of declared type");
  const auto result = py::reinterpret_borrow<A>(value);
  require(result.ndim() == static_cast<py::ssize_t>(dims.size()) &&
          reinterpret_cast<std::uintptr_t>(result.data()) % alignof(T) == 0,
          "array rank or alignment");
  int axis = 0;
  for (auto n : dims) {
    require(n < 0 || result.shape(axis) == n, "array dimensions");
    ++axis;
  }
  return result;
}

Vector row(const double* p, double bound) {
  Vector v{p[0], p[1], p[2]};
  for (const auto x : v) require(std::abs(x) <= bound, "input value range");
  return v;
}

Matrix rotation(py::handle value) {
  const auto a = array<double>(value, {3, 3});
  return {row(a.data(), 1.001), row(a.data() + 3, 1.001), row(a.data() + 6, 1.001)};
}

Grid scene(py::handle points, py::handle grey, py::handle field) {
  const auto p = array<double>(points, {-1, 3});
  const auto n = p.shape(0);
  require(n >= 1 && n <= maximum, "observation count");
  const auto a = array<double>(grey, {n});
  const auto f = array<float>(field, {height, width, channels});
  Grid grid(f.data(), f.size());
  for (int i = 0; i < n; ++i) grid.append(row(p.data() + 3 * i, 20.0), a.data()[i]);
  return grid;
}

py::array_t<double> search(py::handle xyz, py::handle grey, py::handle field,
                           py::handle matrix, py::handle starts, double gain) {
  const auto grid = scene(xyz, grey, field);
  const auto m = rotation(matrix);
  const auto plans = array<double>(starts, {-1, 3});
  const auto n = plans.shape(0);
  require(n >= 1 && n <= count, "search candidates");
  py::array_t<double> scores(n);
  for (int i = 0; i < n; ++i)
    scores.mutable_data()[i] = error(grid, times(m, row(plans.data() + 3 * i, .18)), gain);
  return scores;
}

py::tuple terms(py::handle xyz, py::handle grey, py::handle field,
                py::handle matrix, py::handle x, double gain, bool reverse) {
  const auto grid = scene(xyz, grey, field);
  const auto m = rotation(matrix);
  const auto u = array<double>(x, {3});
  Linearization out;
  linearize(grid, m, row(u.data(), .18), gain, reverse, out);
  py::array_t<double> e(out.used);
  py::array_t<double> g({out.used, 4});
  std::memcpy(e.mutable_data(), out.residual.data(), out.used * sizeof(double));
  std::memcpy(g.mutable_data(), out.jacobian.data(), out.used * 4 * sizeof(double));
  return py::make_tuple(e, g);
}
tiles::Projection projection(py::handle state) {
  const auto a = array<double>(state, {6});
  tiles::Parameters q{};
  std::copy_n(a.data(), q.size(), q.begin());
  return tiles::Projection(q);
}

py::tuple plane_maps(py::handle state) {
  const auto p = projection(state);
  py::array_t<float> left({tiles::samples, 1, 2}), right({tiles::samples, 1, 2});
  p.maps(left.mutable_data(), right.mutable_data(), left.size());
  return py::make_tuple(left, right);
}

py::tuple plane_step(py::handle state, py::handle left, py::handle right,
                     double scale, bool tiled, bool last) {
  const auto p = projection(state);
  const auto a = array<float>(left, {tiles::samples, 1, channels});
  const auto b = array<float>(right, {tiles::samples, 1, channels});
  const auto fit = tiles::accumulate(p, a.data(), b.data(), a.size(), scale, tiled, last);
  py::array_t<double> gram({6, 6}), rhs(6), texture({2, 2});
  for (int r = 0; r < 6; ++r) {
    rhs.mutable_data()[r] = fit.normal.rhs[r];
    for (int c = 0; c < 6; ++c) {
      gram.mutable_data()[6 * r + c] = fit.normal.gram[std::max(r,c)][std::min(r,c)];
    }
  }
  auto t = texture.mutable_data();
  t[0] = fit.texture_xx / tiles::samples;
  t[1] = t[2] = fit.texture_xy / tiles::samples;
  t[3] = fit.texture_yy / tiles::samples;
  return py::make_tuple(gram, rhs, texture, fit.deviation, fit.median_abs,
                        fit.normal.sum / tiles::samples);
}
}  // namespace

PYBIND11_MODULE(_ground_alignment, m) {
  m.def("search", &search);
  m.def("terms", &terms);
  m.def("plane_maps", &plane_maps);
  m.def("plane_step", &plane_step);
}
