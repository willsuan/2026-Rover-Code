// Strict array shape, precision, layout and scale checks. Copy the numerical
// inputs before releasing the interpreter and own the model for its lifetime.
#include "ensemble.hpp"

#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {
using namespace transfer;
template <class T> using Array = py::array_t<T, py::array::c_style>;

// No direct dereference of caller memory. C-contiguous arrays need not be
// aligned.
template <class T, std::size_t N>
void copy(py::handle obj, std::array<T, N> &values, int rows = 0) {
  check(Array<T>::check_(obj), "array precision or layout");
  auto x = py::reinterpret_borrow<Array<T>>(obj);
  check(x.size() == N &&
            (rows ? x.ndim() == 2 && x.shape(0) == rows : x.ndim() == 1),
        "parameter shape");
  std::memcpy(values.data(), x.data(), N * sizeof(T));
}

template <int N, int M>
void load(Affine<N, M> &layer, const py::dict &d, const char *w,
          const char *b) {
  check(d.contains(w) && d.contains(b), "missing network parameters");
  std::array<float, N * M> values;
  copy(d[w], values, M);
  copy(d[b], layer.bias);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < M; ++j)
      layer.weight[i][j] = values[j * N + i];
}

Weights weights(const py::dict &d) {
  check(d.size() == 20 && d.contains("encoder.project.0.weight") &&
            d.contains("encoder.project.0.bias"),
        "unexpected network parameters");
  Weights w;
  load(w.sense, d, "encoder.body.0.weight", "encoder.body.0.bias");
  load(w.local, d, "encoder.body.2.weight", "encoder.body.2.bias");
  copy(d["encoder.project.0.weight"], w.gain);
  copy(d["encoder.project.0.bias"], w.bias);
  load(w.project, d, "encoder.project.1.weight", "encoder.project.1.bias");
  load(w.encode, d, "start.0.weight", "start.0.bias");
  load(w.start, d, "start.2.weight", "start.2.bias");
  load(w.request, d, "gru.weight_ih_l0", "gru.bias_ih_l0");
  load(w.hidden, d, "gru.weight_hh_l0", "gru.bias_hh_l0");
  load(w.read, d, "rate.0.weight", "rate.0.bias");
  load(w.rate, d, "rate.2.weight", "rate.2.bias");
  return w;
}

Fit calibration(const py::dict &d) {
  check(d.size() == 4 && d.contains("lag") && d.contains("persistence") &&
            d.contains("plant") && d.contains("bank"),
        "plant parameters");
  Fit fit;
  copy(d["lag"], fit.lag);
  copy(d["persistence"], fit.persistence);
  std::array<double, 48> plant;
  std::array<double, 120> bank;
  copy(d["plant"], plant, 3);
  copy(d["bank"], bank, 3);
  for (int j = 0; j < 3; ++j) {
    std::copy_n(plant.data() + 16 * j, 16, fit.plant[j].data());
    std::copy_n(bank.data() + 40 * j, 40, fit.bank[j].data());
  }
  return fit;
}

template <class Math> void bind(py::module_ &m, const char *name) {
  using Reader = Ensemble<Math>;
  py::class_<Reader>(m, name)
      .def(py::init([](const py::dict &prior, const py::tuple &networks,
                       bool odom) {
             check(networks.size() == Seeds, "expected exactly three fits");
             std::array<Weights, Seeds> p;
             for (int i = 0; i < Seeds; ++i) {
               check(py::isinstance<py::dict>(networks[i]),
                     "expected state mapping");
               p[i] = weights(py::reinterpret_borrow<py::dict>(networks[i]));
             }
             return std::make_unique<Reader>(calibration(prior), p, odom);
           }),
           py::arg("prior").noconvert(), py::arg("networks").noconvert(),
           py::arg("odometry").noconvert())
      .def(
          "forecast",
          [](const Reader &r, const Array<double> &history,
             const Array<double> &plans, bool share) {
            check(history.ndim() == 2 && history.shape(0) == Past &&
                      history.shape(1) == 8,
                  "expected one shared history");
            check(plans.ndim() == 3 && plans.shape(0) > 0 &&
                      plans.shape(0) <= Plans && plans.shape(1) > 0 &&
                      plans.shape(1) <= Horizon && plans.shape(2) == 2,
                  "expected a bounded menu");
            int n = static_cast<int>(plans.shape(0)),
                t = static_cast<int>(plans.shape(1));
            History h;
            for (int i = 0; i < Past; ++i)
              std::memcpy(h[i].data(), history.data(i, 0), 8 * sizeof(double));
            std::vector<double> u(plans.size());
            std::memcpy(u.data(), plans.data(), u.size() * sizeof(double));
            Report result;
            {
              py::gil_scoped_release unlocked;
              result = r.forecast(h, u, n, t, share);
            }
            py::array_t<double> movement({n, t, 3}), prior({n, t, 3}),
                spread({n, t});
            for (int i = 0; i < n * t; ++i) {
              const Path &path = result.paths[i];
              std::copy_n(path.estimate.data(), 3,
                          movement.mutable_data() + 3 * i);
              std::copy_n(path.prior.data(), 3, prior.mutable_data() + 3 * i);
              spread.mutable_data()[i] = path.disagreement;
            }
            return py::make_tuple(movement, prior, spread, result.updates);
          },
          py::arg("history").noconvert(), py::arg("control").noconvert(),
          py::arg("share").noconvert());
}
} // namespace

PYBIND11_MODULE(_recorded_motion, m) {
  bind<motion::Standard>(m, "Standard");
  bind<motion::Rational>(m, "Rational");
}
