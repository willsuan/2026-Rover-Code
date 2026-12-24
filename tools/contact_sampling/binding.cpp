#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "sampling.hpp"

namespace py = pybind11;

namespace {
using Array = py::array_t<double, py::array::c_style>;

contact::Model from_python(const py::object& model) {
  auto mj = py::module_::import("mujoco");
  if (!py::isinstance(model, mj.attr("MjModel")) ||
      mj.attr("mj_version")().cast<int>() != mjVERSION_HEADER)
    throw std::invalid_argument("expected a local MuJoCo 3.3.7 model");
  const auto n = mj.attr("mj_sizeModel")(model).cast<int>();
  if (n < 1 || n > 2000000)
    throw std::invalid_argument("unsupported fixture size");
  py::array_t<std::uint8_t> buffer(n);
  mj.attr("mj_saveModel")(model, py::none(), buffer);
  return contact::clone(buffer.data(), n);
}

py::tuple simulate(const py::object& source, const Array& state,
                   const Array& controls, int workers) {
  auto model = from_python(source);
  const contact::Rig rig(model.get());
  if (state.ndim() != 1 || state.shape(0) != rig.state_size ||
      controls.ndim() != 3 || controls.shape(2) != contact::wheels ||
      controls.shape(0) < 1 || controls.shape(0) > 256 ||
      controls.shape(1) < 1 || controls.shape(1) > 200 ||
      !state.attr("flags").attr("aligned").cast<bool>() ||
      !controls.attr("flags").attr("aligned").cast<bool>())
    throw std::invalid_argument("fixture snapshot or control dimensions");
  const int n = static_cast<int>(controls.shape(0));
  const int steps = static_cast<int>(controls.shape(1));
  // The native workers use private copies even if the caller shares arrays.
  std::vector<double> initial(state.data(), state.data() + state.size());
  std::vector<double> requested(controls.data(), controls.data() + controls.size());
  Array poses({n, steps + 1, contact::nq});
  Array forces({n, steps, contact::reads});
  py::array_t<std::int32_t> part({n, steps, contact::reads});
  auto* p = poses.mutable_data();
  auto* f = forces.mutable_data();
  auto* k = part.mutable_data();
  {
    py::gil_scoped_release release;
    rig.run(initial.data(), requested.data(), n, steps, workers, p, f, k);
  }
  return py::make_tuple(poses, forces, part);
}
}  // namespace

PYBIND11_MODULE(_contact_sampling, m) {
  if (mj_version() != mjVERSION_HEADER)
    throw std::runtime_error("simulator library version mismatch");
  m.def("simulate", &simulate, py::arg("model"), py::arg("state").noconvert(),
        py::arg("controls").noconvert(), py::arg("workers") = 1);
}
