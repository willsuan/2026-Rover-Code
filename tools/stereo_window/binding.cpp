#include "elimination.hpp"

#include <cstdint>
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
using namespace stereo_window;

template<class T>
auto array(py::handle value, std::initializer_list<py::ssize_t> shape) {
  using A = py::array_t<T, py::array::c_style>;
  check(A::check_(value), "expected a contiguous array of the declared type");
  const auto result = py::reinterpret_borrow<A>(value);
  check(result.ndim()==static_cast<py::ssize_t>(shape.size()) &&
        reinterpret_cast<std::uintptr_t>(result.data())%alignof(T)==0,
        "bad array rank or alignment");
  int axis = 0;
  for (const auto size:shape) {
    check(size < 0 || result.shape(axis)==size,"unexpected dimensions");
    ++axis;
  }
  return result;
}

Problem prepare(py::handle calibration, int cameras, int points, py::handle view,
                py::handle point, py::handle pixel) {
  const auto c = array<double>(calibration,{5});
  const auto v = array<std::int64_t>(view,{-1});
  const auto n = v.shape(0);
  check(n>=2 && n<=max_observations,"observation count");
  const auto p = array<std::int64_t>(point,{n});
  const auto y = array<double>(pixel,{n,3});
  const auto* t = c.data();
  return Problem({t[0],t[1],t[2],t[3],t[4]},cameras,points,static_cast<int>(n),
                 v.data(),p.data(),y.data());
}

Reduction reduce(const Problem& x, py::handle cameras, py::handle landmarks,
                 double width, double ratio) {
  const auto a = array<double>(cameras,{x.cameras(),4,4});
  const auto b = array<double>(landmarks,{x.points(),3});
  return x.reduce(a.data(),b.data(),width,ratio);
}

py::tuple system_arrays(const Reduction& x) {
  py::array_t<double> h({x.n,x.n}), rhs(x.n);
  std::memcpy(h.mutable_data(),x.h.data(),sizeof(double)*x.h.size());
  std::memcpy(rhs.mutable_data(),x.rhs.data(),sizeof(double)*x.rhs.size());
  return py::make_tuple(h,rhs);
}

py::array_t<double> recover(const Reduction& x, py::handle update) {
  const auto step = array<double>(update,{x.n});
  py::array_t<double> result({static_cast<int>(x.leaves.size()),3});
  x.recover(step.data(),result.mutable_data());
  return result;
}

py::array_t<double> squared(const Reduction& x) {
  py::array_t<double> result(x.squared.size());
  std::memcpy(result.mutable_data(),x.squared.data(),sizeof(double)*x.squared.size());
  return result;
}
}  // namespace

PYBIND11_MODULE(_stereo_window, m) {
  using namespace stereo_window;
  py::register_exception<Lost>(m,"Lost",PyExc_ValueError);
  py::class_<Reduction>(m,"Reduction")
      .def("equations",&system_arrays)
      .def("recover",&recover)
      .def("squared_errors",&squared);
  py::class_<Problem>(m,"Problem")
      .def(py::init(&prepare))
      .def("reduce",&reduce);
}
