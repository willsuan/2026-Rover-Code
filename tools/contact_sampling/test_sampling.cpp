#include "sampling.hpp"
#include <iostream>
#include <sstream>

namespace {
int test_batch() {
  // Minimal falling hull with the correct actuator and joint dimensions.
  // This checks buffers and contact sampling, not the vehicle's dynamics.
  const std::array<std::string, 6> names = {
    "wheel_front_left", "wheel_middle_left", "wheel_rear_left",
    "wheel_front_right", "wheel_middle_right", "wheel_rear_right"
  };
  std::ostringstream text;
  text << "<mujoco><option timestep='0.002' integrator='implicitfast'/>"
          "<worldbody><geom name='ground' type='plane' size='1 1 .1'/>"
          "<body pos='0 0 .15'><freejoint/>"
          "<geom name='hull' type='box' size='.3 .3 .1'/>";
  for (int i = 0; i < 10; ++i) {
    const std::string name = i < 6 ? "tire_" + names[i] : "part_" + std::to_string(i);
    text << "<body><joint name='j" << i << "' type='hinge'/>"
         << "<geom name='" << name << "' size='.02' contype='0' conaffinity='0'/>";
    if (i >= 6)
      text << "<geom size='.02' contype='0' conaffinity='0'/>";
    text << "</body>";
  }
  text << "</body></worldbody><actuator>";
  for (int i = 0; i < 6; ++i)
    text << "<motor name='" << names[i] << "' joint='j" << i << "'/>";
  text << "<motor name='linkage' joint='j6'/></actuator></mujoco>";
  contact::Storage storage;
  const auto spec = text.str();
  if (mj_addBufferVFS(&storage.files, "test.xml", spec.data(),
                      static_cast<int>(spec.size())) != 0) return 8;
  char error[1000] = {};
  contact::Model m(mj_loadXML("test.xml", &storage.files,
                               error, sizeof(error)), mj_deleteModel);
  if (!m) {
    std::cerr << error << std::endl;
    return 9;
  }
  contact::Rig r(m.get());
  contact::Data d(mj_makeData(m.get()), mj_deleteData);
  if (!d) return 10;
  std::vector<double> state(r.state_size);
  mj_getState(m.get(), d.get(), state.data(), mjSTATE_INTEGRATION);
  constexpr int count = 4, ticks = 12;
  std::vector<double> controls(count * ticks * contact::wheels);
  std::vector<double> positions(count * (ticks + 1) * contact::nq);
  std::vector<double> forces(count * ticks * contact::reads);
  std::vector<std::int32_t> parts(forces.size());
  auto q = positions, f = forces;
  auto p = parts;
  r.run(state.data(), controls.data(), count, ticks, 3, positions.data(),
        forces.data(), parts.data());
  r.run(state.data(), controls.data(), count, ticks, 1, q.data(), f.data(), p.data());
  if (q != positions || f != forces || p != parts) return 11;
  if (*std::max_element(f.begin(), f.end()) <= 1.) return 12;
  for (std::size_t i = 0; i < f.size(); ++i)
    if ((f[i] > 0.0) != (p[i] == mj_name2id(m.get(), mjOBJ_GEOM, "hull"))) return 13;
  try {
    r.run(state.data(), controls.data(), 257, ticks, 1, q.data(), f.data(), p.data());
    return 14;
  } catch (const std::invalid_argument&) {}
  return 0;
}
}  // namespace

int main() {
  if (mj_version() != 337) return 1;
  try {
    contact::Rig invalid(nullptr);
    return 2;
  } catch (const std::invalid_argument&) {}
  try {
    contact::clone(nullptr, 0);
    return 3;
  } catch (const std::invalid_argument&) {}
  constexpr char xml[] =
      "<mujoco><worldbody><geom type='plane' size='1 1 0.1'/>"
      "<body><freejoint/><geom type='sphere' size='0.1'/>"
      "</body></worldbody></mujoco>";
  contact::Storage storage;
  if (mj_addBufferVFS(&storage.files, "fixture.xml", xml, sizeof(xml)) != 0)
    return 4;
  char error[1000] = {};
  contact::Model original(mj_loadXML("fixture.xml", &storage.files,
                                     error, sizeof(error)), mj_deleteModel);
  if (!original) {
    std::cerr << error << std::endl;
    return 5;
  }
  const int n = mj_sizeModel(original.get());
  std::vector<unsigned char> data(n);
  mj_saveModel(original.get(), nullptr, data.data(), n);
  auto copy = contact::clone(data.data(), n);
  if (copy->nbody != original->nbody || copy->nq != original->nq) return 6;
  // Reject a well-formed but different simulator model.
  try {
    contact::Rig invalid(copy.get());
    return 7;
  } catch (const std::invalid_argument&) {}
  return test_batch();
}
