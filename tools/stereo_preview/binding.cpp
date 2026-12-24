// The binding checks dtype, C layout, alignment and axes before the C++ core.
#include "sampling.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cstring>

namespace py = pybind11;
namespace {
using namespace stereo_preview;

template <typename T>
auto checked(py::handle data, std::initializer_list<py::ssize_t> shape) {
  using Array = py::array_t<T, py::array::c_style>;
  require(Array::check_(data), "array dtype or layout");
  const auto a = py::reinterpret_borrow<Array>(data);
  require(a.ndim()==static_cast<py::ssize_t>(shape.size()) &&
          reinterpret_cast<std::uintptr_t>(a.data())%alignof(T)==0, "rank or alignment");
  int i=0;
  for (auto n : shape) {
    if (n>=0) require(a.shape(i)==n, "invalid dimensions");
    ++i;
  }
  return a;
}

Projector create(py::handle rays, py::handle offset, double scale) {
  auto r = checked<double>(rays,{Height,Width,3});
  auto v = checked<double>(offset,{3});
  return Projector(r.data(),r.size(),{v.at(0),v.at(1),v.at(2)},scale);
}

py::tuple project(const Projector& camera, py::handle disparity) {
  auto d = checked<std::uint16_t>(disparity,{Height,Width});
  auto result = camera.project(d.data(),d.size());
  py::array_t<float> grid({2,Rows,Columns});
  std::memcpy(grid.mutable_data(),result.grid.data(),2*Cells*sizeof(float));
  py::object plane = py::none();
  const char* reason = "";
  if (result.status==Status::OK) {
    const Vec& n = result.plane;
    plane = py::make_tuple(n.x,n.y,n.z);
  } else {
    reason = (result.status==Status::Ground) ? "insufficient_ground" : "sparse_view";
  }
  return py::make_tuple(grid,plane,result.points,reason);
}

py::array_t<float> tracks(py::handle grid, py::handle shape, py::handle transforms) {
  auto f = checked<float>(grid,{1,2,Rows,Columns});
  auto g = checked<double>(shape,{6,5,3,2});
  auto t = checked<float>(transforms,{-1,Steps,4});
  require(t.shape(0)>=1 && t.shape(0)<=256,"trajectory count");
  const int n = static_cast<int>(t.shape(0));
  py::array_t<float> output({n,Steps,6,5,3,2});
  sample_all(f.data(),g.data(),t.data(),n,output.mutable_data());
  return output;
}
}  // namespace

PYBIND11_MODULE(_stereo_preview, m) {
  py::class_<Projector>(m,"Projector")
      .def(py::init(&create))
      .def("project",&project);
  m.def("tracks",&tracks);
}
