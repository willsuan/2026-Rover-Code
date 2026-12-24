#include "survey.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cstring>

namespace py = pybind11;
namespace {
py::tuple project(const survey_native::Projector& camera, py::handle value, bool rays) {
  using namespace stereo_preview;
  using Array = py::array_t<std::uint16_t, py::array::c_style>;
  require(Array::check_(value), "uint16 contiguous image");
  auto d = py::reinterpret_borrow<Array>(value);
  require(d.ndim()==2 && d.shape(0)==Height && d.shape(1)==Width &&
          reinterpret_cast<std::uintptr_t>(d.data()) % alignof(std::uint16_t) == 0,
          "frame dimensions or alignment");
  const auto out = camera.project(d.data(),d.size(),rays);
  const auto& r = out.preview;
  py::array_t<float> grid({2,Rows,Columns});
  py::array_t<float> features({survey_native::Channels,Rows,Columns});
  std::memcpy(grid.mutable_data(),r.grid.data(),r.grid.size()*sizeof(float));
  std::memcpy(features.mutable_data(),out.layers.data(),out.layers.size()*sizeof(float));
  py::object plane = py::none();
  const char* reason = "";
  if (r.status==Status::OK) {
    plane = py::make_tuple(r.plane.x,r.plane.y,r.plane.z);
  } else {
    reason = r.status==Status::Ground ? "insufficient_ground" : "sparse_view";
  }
  return py::make_tuple(features,grid,plane,r.points,reason);
}
}

PYBIND11_MODULE(_survey_native,m) {
  py::class_<survey_native::Projector>(m,"Projector")
    .def(py::init<>()).def("project",&project,py::arg("frame"),py::arg("rays")=true);
}
