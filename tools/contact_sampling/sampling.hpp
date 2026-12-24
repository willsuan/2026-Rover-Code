#pragma once

#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace contact {
static_assert(mjVERSION_HEADER == 337, "Use the MuJoCo 3.3.7 headers");
static_assert(std::is_same_v<mjtNum, double>, "Double precision required");
constexpr int wheels = 6, nq = 17, substeps = 10, reads = substeps + 1;
using Model = std::unique_ptr<mjModel, decltype(&mj_deleteModel)>;
using Data = std::unique_ptr<mjData, decltype(&mj_deleteData)>;

struct Storage {
  mjVFS files{};
  Storage() { mj_defaultVFS(&files); }
  ~Storage() { mj_deleteVFS(&files); }
  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;
};

// Only use in-memory models freshly serialized by the matching Python package.
inline Model clone(const void* buffer, int length) {
  if (mj_version() != mjVERSION_HEADER || !buffer || length < 1 || length > 2000000)
    throw std::invalid_argument("unsupported simulator build or model size");
  Storage vfs;
  constexpr auto file = "local_fixture.mjb";
  if (mj_addBufferVFS(&vfs.files, file, buffer, length) != 0)
    throw std::runtime_error("cannot stage in-memory model");
  Model model(mj_loadModel(file, &vfs.files), mj_deleteModel);
  if (!model) throw std::runtime_error("cannot reconstitute simulator model");
  return model;
}

struct Rig {
  const mjModel* m;
  int state_size;
  std::vector<bool> tires;

  explicit Rig(const mjModel* model)
      : m(model), state_size(0) {
    if (!m || m->nq != nq || m->nv != 16 || m->nu != 7 ||
        m->opt.timestep != 0.002 || m->opt.integrator != mjINT_IMPLICITFAST ||
        m->ngeom < 16 || m->ngeom > 320 || m->nplugin != 0)
      throw std::invalid_argument("expected the 2 ms articulated fixture");
    state_size = mj_stateSize(m, mjSTATE_INTEGRATION);
    tires.assign(m->ngeom, false);
    const std::array<std::string, wheels> names = {
      "wheel_front_left", "wheel_middle_left", "wheel_rear_left",
      "wheel_front_right", "wheel_middle_right", "wheel_rear_right"
    };
    for (int j = 0; j < wheels; ++j) {
      if (mj_name2id(m, mjOBJ_ACTUATOR, names[j].c_str()) != j)
        throw std::invalid_argument("actuator order");
      const auto k = mj_name2id(m, mjOBJ_GEOM, ("tire_" + names[j]).c_str());
      if (k < 0) throw std::invalid_argument("missing wheel geometry");
      tires[k] = true;
    }
    if (mj_name2id(m, mjOBJ_ACTUATOR, "linkage") != wheels)
      throw std::invalid_argument("missing linkage actuator");
  }

  // Keep the highest normal force per non-tire contact pair. A zero
  // force and an absent active contact both produce a zero sample.
  void read(const mjData* d, double& peak, std::int32_t& part) const {
    peak = 0.0;
    part = -1;
    for (int k = 0; k < d->ncon; ++k) {
      const int a = d->contact[k].geom[0], b = d->contact[k].geom[1];
      if (a < 0 || b < 0 || a >= m->ngeom || b >= m->ngeom)
        throw std::runtime_error("unsupported deformable contact");
      if (tires[a] || tires[b]) continue;
      mjtNum f[6];
      mj_contactForce(m, d, k, f);
      if (!std::isfinite(f[0])) throw std::runtime_error("nonfinite contact");
      if (f[0] > peak) {
        peak = f[0];
        part = m->geom_bodyid[a] ? a : b;
      }
    }
  }

  void simulate(const double* state, const double* controls, int ticks,
                double* poses, double* forces, std::int32_t* parts) const {
    Data data(mj_makeData(m), mj_deleteData);
    auto* d = data.get();
    if (!d) throw std::runtime_error("simulator allocation");
    mj_setState(m, d, state, mjSTATE_INTEGRATION);
    mj_forward(m, d);
    std::copy_n(d->qpos, nq, poses);
    const auto start = d->time;
    for (int t = 0; t < ticks; ++t) {
      std::copy_n(controls + t * wheels, wheels, d->ctrl);
      for (int s = 0; s < substeps; ++s) {
        // mj_step leaves the contacts used by this integration step.
        // A further mj_forward here would alter warm-start behaviour.
        mj_step(m, d);
        read(d, forces[t * reads + s], parts[t * reads + s]);
      }
      // Match the explicit observation at every 20 ms boundary in Rig.tick.
      mj_forward(m, d);
      read(d, forces[t * reads + substeps], parts[t * reads + substeps]);
      std::copy_n(d->qpos, nq, poses + (t + 1) * nq);
      if (std::abs(d->time - start - (t + 1) * 0.020) > 1e-8)
        throw std::runtime_error("unexpected simulator clock");
      for (int k = 0; k < mjNWARNING; ++k)
        if (d->warning[k].number) throw std::runtime_error("simulator warning");
    }
  }

  void run(const double* state, const double* controls, int count, int ticks,
           int workers, double* poses, double* forces, std::int32_t* parts) const {
    if (count < 1 || count > 256 || ticks < 1 || ticks > 200 ||
        workers < 1 || workers > 8 || !state || !controls || !poses || !forces || !parts)
      throw std::invalid_argument("plan sizes or buffers");
    for (int i = 0; i < state_size; ++i)
      if (!std::isfinite(state[i])) throw std::invalid_argument("nonfinite state");
    for (int i = 0; i < count * ticks * wheels; ++i)
      if (!std::isfinite(controls[i]) || std::abs(controls[i]) > 15.0)
        throw std::invalid_argument("invalid servo request");
    const int lanes = std::min(workers, count);
    auto lane = [&](int offset) {
      for (int i = offset; i < count; i += lanes)
        simulate(state, controls + i * ticks * wheels, ticks,
                 poses + i * (ticks + 1) * nq, forces + i * ticks * reads,
                 parts + i * ticks * reads);
    };
    std::vector<std::future<void>> tasks;
    for (int j = 1; j < lanes; ++j)
      tasks.push_back(std::async(std::launch::async, lane, j));
    lane(0);
    for (auto& task : tasks) task.get();
  }
};
}  // namespace contact
