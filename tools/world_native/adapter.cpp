// Strict typed NumPy boundary. The core itself has no Python dependencies.
#include "motion.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstring>
#include <vector>

namespace py = pybind11;
namespace {
using namespace motion;
using Array = py::array_t<double, py::array::c_style>;

template <class T>
py::array_t<T, py::array::c_style> checked(py::handle value) {
  using A = py::array_t<T, py::array::c_style>;
  check(A::check_(value), "parameter dtype or layout");
  return py::reinterpret_borrow<A>(value);
}

template <int In, int Out>
void load(Affine<In, Out>& layer, py::dict state, const char* kernel, const char* bias) {
  auto w = checked<float>(state[kernel]);
  auto b = checked<float>(state[bias]);
  check(w.ndim() == 2 && w.shape(0) == Out && w.shape(1) == In &&
        b.ndim() == 1 && b.shape(0) == Out, "parameter dimensions");
  std::memcpy(layer.bias.data(), b.data(), Out * sizeof(float));
  for (int i = 0; i < Out; ++i) {
    Vector<In> row;
    std::memcpy(row.data(), w.data(i), In * sizeof(float));
    for (int j = 0; j < In; ++j) layer.weight[j][i] = row[j];
  }
}

Weights network(py::dict state) {
  Weights w;
  check(state.size() == 10, "expected five linear layers");
  load(w.initial, state, "initial.weight", "initial.bias");
  load(w.input, state, "core.weight_ih_l0", "core.bias_ih_l0");
  load(w.recurrent, state, "core.weight_hh_l0", "core.bias_hh_l0");
  load(w.hidden, state, "decode.0.weight", "decode.0.bias");
  load(w.head, state, "decode.2.weight", "decode.2.bias");
  return w;
}

Response response(py::object src, bool limited) {
  Response r;
  r.scale = src.attr("scale").cast<double>();
  r.delay = src.attr("delay").cast<int>();
  r.tau = src.attr("tau").cast<double>();
  check(src.attr("nonlinear").ptr() == Py_True &&
        src.attr("actuator").is_none() != limited, "reference type");
  auto beta = checked<double>(src.attr("coefficients"));
  check(beta.ndim() == 2 && beta.shape(0) == 9 && beta.shape(1) == 3,
        "response coefficients");
  for (int i = 0; i < 9; ++i) {
    std::memcpy(r.coefficients[i].data(), beta.data(i), 3 * sizeof(double));
  }
  return r;
}

Calibration calibration(int domain, py::object src) {
  Calibration c;
  c.domain = domain;
  c.speed = src.attr("speed").cast<double>();
  c.turn = src.attr("turn").cast<double>();
  c.nominal = response(src.attr("nominal"), false);
  py::object limited = src.attr("bounded");
  c.limited = response(limited, true);
  py::object a = limited.attr("actuator");
  check(a.attr("tau").cast<double>() == c.limited.tau &&
        a.attr("delay").cast<int>() == c.limited.delay &&
        py::isinstance<py::bool_>(a.attr("coupled")), "actuator mismatch");
  c.coupled = a.attr("coupled").cast<bool>();
  c.cap = a.attr("cap").cast<double>();
  c.rate = a.attr("rate").cast<double>();
  return c;
}

template <class Math>
void bind(py::module_& module, const char* name) {
  using Engine = Predictor<Math>;
  py::class_<Engine>(module, name)
      .def(py::init([](py::dict state, py::object src, int domain) {
        return Engine(network(state), calibration(domain, src));
      }))
      .def("rollout", [](const Engine& engine, const Array& initial, const Array& plan) {
        check(initial.ndim() == 2 && plan.ndim() == 3 &&
              initial.shape(1) == 2 && initial.shape(0) == plan.shape(0) &&
              plan.shape(1) == Steps && plan.shape(2) == 2, "input shape");
        const auto count = initial.shape(0);
        check(count >= 1 && count <= 4096, "query count");
        // Copy before releasing the GIL. Concurrent NumPy writes must never
        // affect a prediction between validation and the last recurrent step.
        std::vector<Query> queries(count);
        for (py::ssize_t i = 0; i < count; ++i) {
          std::memcpy(queries[i].initial.data(), initial.data(i), 2 * sizeof(double));
          for (int k = 0; k < Steps; ++k) {
            std::memcpy(queries[i].plan[k].data(), plan.data(i, k), 2 * sizeof(double));
          }
        }
        py::array_t<double> poses({count, py::ssize_t(Steps), py::ssize_t(3)});
        py::array_t<double> wheels({count, py::ssize_t(Steps), py::ssize_t(2)});
        auto path = poses.mutable_unchecked<3>();
        auto wheel = wheels.mutable_unchecked<3>();
        {
          py::gil_scoped_release release;
          for (py::ssize_t i = 0; i < count; ++i) {
            const auto result = engine(queries[i]);
            for (int k = 0; k < Steps; ++k) {
              for (int j = 0; j < 3; ++j) path(i,k,j) = result.pose[k][j];
              for (int j = 0; j < 2; ++j) wheel(i,k,j) = result.wheel[k][j];
            }
          }
        }
        return py::make_tuple(poses, wheels);
      }, py::arg("initial").noconvert(), py::arg("plan").noconvert());
}
}  // namespace

PYBIND11_MODULE(_rover_motion, m) {
  bind<motion::Standard>(m, "Standard");
  bind<motion::Rational>(m, "Rational");
}
