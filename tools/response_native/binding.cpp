// Typed array boundary for one immutable controller model and one history.
#include "decoder.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <memory>
#include <string>

namespace py = pybind11;
namespace {
using namespace camera_response;
using Array = py::array_t<float, py::array::c_style>;

Array checked(py::handle x) {
  require(Array::check_(x), "expected contiguous float32 buffer");
  return py::reinterpret_borrow<Array>(x);
}

Buffer copy(const Array &x) {
  Buffer y(x.size());
  std::memcpy(y.data(), x.data(), y.size() * sizeof(float));
  return y;
}

template <int N, int M>
void load(Layer<N, M> &out, const py::dict &w, const char *matrix,
          const char *offset, int start = 0, int width = N) {
  require(w.contains(matrix), "missing weight");
  auto x = checked(w[matrix]);
  require(x.ndim() == 2 && x.shape(0) == M && x.shape(1) == width &&
              start >= 0 && start + N <= width,
          "matrix shape");
  const auto data = copy(x);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j)
      out.weight[j * M + i] = data[i * width + start + j];
  if (offset != nullptr) {
    require(w.contains(offset), "missing bias");
    auto b = checked(w[offset]);
    require(b.ndim() == 1 && b.size() == M, "bias shape");
    std::memcpy(out.bias.data(), b.data(), M * sizeof(float));
  }
}

Parameters unpack(const py::dict &w) {
  require(w.size() == 14, "recurrent model expected");
  Parameters p;
  load(p.read, w, "encode.weight_ih_l0", "encode.bias_ih_l0");
  load(p.retain, w, "encode.weight_hh_l0", "encode.bias_hh_l0");
  load(p.seed, w, "seed.weight", "seed.bias");
  load(p.input, w, "step.weight_ih_l0", nullptr, 0, Basis + Width);
  load(p.constant, w, "step.weight_ih_l0", "step.bias_ih_l0", Basis, Basis + Width);
  load(p.recurrent, w, "step.weight_hh_l0", "step.bias_hh_l0");
  load(p.project, w, "project.weight", "project.bias");
  load(p.output, w, "output.weight", "output.bias");
  return p;
}

template <class Math>
struct Prepared {
  std::shared_ptr<const Decoder<Math>> model;
  Condition context;
};

template <class Math>
void bind(py::module_ &m, const char *name) {
  using Engine = Decoder<Math>;
  using Session = Prepared<Math>;
  py::class_<Session>(m, (std::string(name) + "State").c_str())
      .def_property_readonly("state", [](const Session &s) {
        py::array_t<float> out({2, Width});
        std::memcpy(out.mutable_data(), s.context.state.data(), 2 * Width * sizeof(float));
        return out;
      })
      .def("forecast", [](const Session &s, const Array &x, bool share) {
        require(x.ndim() == 3 && x.shape(2) == Basis && x.shape(0) >= 1 &&
                    x.shape(0) <= MaxPlans && x.shape(1) >= 1 && x.shape(1) <= MaxSteps,
                "one plan batch of at most 256 by 30");
        const int n = static_cast<int>(x.shape(0));
        const int t = static_cast<int>(x.shape(1));
        const Buffer basis = copy(x);
        Result output;
        {
          py::gil_scoped_release release;
          output = s.model->forecast(s.context, basis, n, t, share);
        }
        py::array_t<float> y({2 * n, t, 3});
        std::memcpy(y.mutable_data(), output.mirrored.data(),
                    output.mirrored.size() * sizeof(float));
        return py::make_tuple(y, output.distinct);
      }, py::arg("basis").noconvert(), py::arg("share"));

  py::class_<Engine, std::shared_ptr<Engine>>(m, name)
      .def(py::init([](const py::dict &parameters) {
        return std::make_shared<Engine>(unpack(parameters));
      }))
      .def("condition", [](std::shared_ptr<Engine> model, const Array &history,
                           const Array &meta) {
        require(history.ndim() == 3 && history.shape(0) == 2 &&
                    history.shape(1) == Past && history.shape(2) == Basis &&
                    meta.ndim() == 2 && meta.shape(0) == 2 && meta.shape(1) == Basis,
                "history dimensions");
        return Session{model, model->condition(copy(history), copy(meta))};
      }, py::arg("history").noconvert(), py::arg("statistics").noconvert());
}
}  // namespace

PYBIND11_MODULE(_camera_response, m) {
  bind<motion::Standard>(m, "Standard");
  bind<motion::Rational>(m, "Rational");
  m.attr("backend") = camera_response::Backend;
}
