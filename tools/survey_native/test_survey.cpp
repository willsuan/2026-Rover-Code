#include "survey.hpp"
#include <random>

namespace {
using namespace survey_native;
void check(bool ok) {
  if (!ok) throw std::runtime_error("survey mismatch");
}
}

int main() {
  survey_native::Projector camera;
  std::array<std::uint16_t, Pixels> d{};
  for (const auto n : {0, Pixels-1, Pixels+1}) {
    try {
      camera.project(d.data(),n,true);
      check(false);
    } catch (const std::invalid_argument&) {}
  }
  auto empty = camera.project(d.data(),Pixels,true);
  check(empty.preview.status == Status::Ground);
  for (auto v : empty.layers) check(v == 0);
  for (int j = 0; j < Height; ++j) {
    const double ray = AxisY.z * ((2*j+1-Cy)/Focal) + AxisZ.z;
    for (int i = 0; i < Width; ++i) {
      d[j*Width+i] = static_cast<std::uint16_t>(std::max(0.,std::round(Scale*ray/(-.42-Offset.z))));
    }
  }
  auto a = camera.project(d.data(),Pixels,true);
  auto b = camera.project(d.data(),Pixels,false);
  check(a.preview.status == Status::OK && a.preview.grid==b.preview.grid);
  check(std::abs(a.preview.plane.z+.42)<.001);
  int cells = 0, below = 0;
  for (int i = 0; i < Cells; ++i) {
    bool support = a.preview.grid[Cells+i]>0;
    check((a.layers[8*Cells+i]>=.30)==support);
    cells += support;
    below += a.layers[10*Cells+i]<-.9;
    for (int k = 0; k < Channels; ++k) {
      const int j = k*Cells+i;
      check(k==9 || k==10 ? b.layers[j]==0 : b.layers[j]==a.layers[j]);
    }
  }
  check(cells>900 && below>1800);
  std::minstd_rand rng(13);
  for (int i = 0; i < 64; ++i) {
    for (auto& x : d) if (rng()%40==0) x = rng()%65536;
    auto v = camera.project(d.data(),Pixels,true);
    for (auto y : v.layers) check(std::isfinite(y) && std::abs(y)<4.81);
  }
}
