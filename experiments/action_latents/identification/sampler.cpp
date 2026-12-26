// Record motion, wheel loads, torques and sub-step contact in a single solve.
// Never shares a live model, clock, sensor or servo with the calling program.
#include "sampling.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {
using Array = py::array_t<double, py::array::c_style>;
constexpr int nv = 16;
constexpr int columns = contact::nq + nv + 2 * contact::wheels;
using Indices = std::array<int, contact::wheels>;

contact::Model model_copy(const py::object &obj) {
  auto mj = py::module_::import("mujoco");
  if (!py::isinstance(obj, mj.attr("MjModel")) ||
      mj.attr("mj_version")().cast<int>() != mjVERSION_HEADER)
    throw std::invalid_argument("a matching local fixture is required");
  int n = mj.attr("mj_sizeModel")(obj).cast<int>();
  if (n <= 0 || n > 2000000)
    throw std::invalid_argument("unsupported fixture size");
  py::array_t<std::uint8_t> blob(n);
  mj.attr("mj_saveModel")(obj, py::none(), blob);
  return contact::clone(blob.data(), n);
}

Indices wheel_order(const mjModel *model) {
  Indices ids{};
  for (int i = 0; i < contact::wheels; ++i) {
    const char *name = mj_id2name(model, mjOBJ_ACTUATOR, i);
    if (!name)
      throw std::invalid_argument("missing wheel");
    ids[i] =
        mj_name2id(model, mjOBJ_GEOM, (std::string("tire_") + name).c_str());
    if (ids[i] < 0)
      throw std::invalid_argument("missing wheel shape");
  }
  return ids;
}

void sample(const mjModel *model, const mjData *d, const Indices &wheel,
            double *out) {
  std::copy_n(d->qpos, contact::nq, out);
  std::copy_n(d->qvel, nv, out + contact::nq);
  std::copy_n(d->actuator_force, contact::wheels, out + contact::nq + nv);
  double *load = out + columns - contact::wheels;
  std::fill_n(load, contact::wheels, 0.);
  for (int j = 0; j < d->ncon; ++j) {
    const auto *pair = d->contact[j].geom;
    auto it = std::find(wheel.begin(), wheel.end(), pair[0]);
    if (it == wheel.end())
      it = std::find(wheel.begin(), wheel.end(), pair[1]);
    if (it == wheel.end())
      continue;
    mjtNum f[6];
    mj_contactForce(model, d, j, f);
    load[it - wheel.begin()] += f[0];
  }
  if (!std::all_of(out, out + columns,
                   [](double x) { return std::isfinite(x); }))
    throw std::runtime_error("non-finite motion record");
}

void simulate(const contact::Rig &rig, const double *initial,
              const double *servo, int ticks, const Indices &wheels,
              double *out, double *force) {
  contact::Data data(mj_makeData(rig.m), mj_deleteData);
  if (!data)
    throw std::runtime_error("simulation allocation");
  auto *d = data.get();
  mj_setState(rig.m, d, initial, mjSTATE_INTEGRATION);
  mj_forward(rig.m, d);
  const double start = d->time;
  sample(rig.m, d, wheels, out);
  for (int i = 0; i < ticks; ++i) {
    std::copy_n(servo + i * contact::wheels, contact::wheels, d->ctrl);
    for (int s = 0; s < contact::reads; ++s) {
      // mj_step retains the contact forces used by the solver. Only the
      // explicit end of each 20 ms block performs another forward pass.
      if (s < contact::substeps)
        mj_step(rig.m, d);
      else
        mj_forward(rig.m, d);
      std::int32_t part = -1;
      rig.read(d, force[i * contact::reads + s], part);
    }
    if (std::abs(d->time - start - .020 * (i + 1)) > 1e-8)
      throw std::runtime_error("invalid clock");
    for (const auto &warning : d->warning)
      if (warning.number)
        throw std::runtime_error("solver warning");
    sample(rig.m, d, wheels, out + columns * (i + 1));
  }
}

py::tuple record(const py::object &source, const Array &state,
                 const Array &servo) {
  auto model = model_copy(source);
  const contact::Rig rig(model.get());
  const auto wheels = wheel_order(model.get());
  if (state.ndim() != 1 || state.shape(0) != rig.state_size ||
      servo.ndim() != 3 || servo.shape(2) != contact::wheels ||
      servo.shape(0) < 1 || servo.shape(0) > 32 || servo.shape(1) < 1 ||
      servo.shape(1) > 200 ||
      !state.attr("flags").attr("aligned").cast<bool>() ||
      !servo.attr("flags").attr("aligned").cast<bool>())
    throw std::invalid_argument("rate sampler dimensions");
  std::vector<double> initial(state.data(), state.data() + state.size());
  std::vector<double> commands(servo.data(), servo.data() + servo.size());
  for (double x : initial)
    if (!std::isfinite(x))
      throw std::invalid_argument("non-finite initial state");
  for (double x : commands)
    if (!std::isfinite(x) || std::abs(x) > 15.)
      throw std::invalid_argument("invalid servo");
  int n = static_cast<int>(servo.shape(0)),
      t = static_cast<int>(servo.shape(1));
  Array states({n, t + 1, columns});
  Array contacts({n, t, contact::reads});
  double *a = states.mutable_data(), *b = contacts.mutable_data();
  {
    py::gil_scoped_release release;
    for (int k = 0; k < n; ++k)
      simulate(rig, initial.data(), commands.data() + k * t * contact::wheels,
               t, wheels, a + k * (t + 1) * columns,
               b + k * t * contact::reads);
  }
  return py::make_tuple(states, contacts);
}
} // namespace
PYBIND11_MODULE(_rate_sampler, m) {
  if (mj_version() != mjVERSION_HEADER)
    throw std::runtime_error("simulator version");
  m.def("record", &record, py::arg("model"), py::arg("state").noconvert(),
        py::arg("controls").noconvert());
}
