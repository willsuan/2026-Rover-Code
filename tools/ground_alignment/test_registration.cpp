#include "registration.hpp"
#include "tiles.hpp"

#include <iostream>
#include <limits>

namespace {
using namespace ground_alignment;
void near(double actual, double expected) {
  require(std::abs(actual - expected) < 1.e-9, "numeric mismatch");
}
template <typename Action>
void rejects(Action action) {
  try {
    action();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("accepted bad sample");
}
void stereo_plane() {
  using tiles::Projection;
  const Projection p({0, 0, 2, .5, 1, 0});
  static std::array<float, tiles::samples * 2> x{}, y{};
  p.maps(x.data(), y.data(), x.size());
  near(x[0], 19.);
  near(y[0], 17.);
  near(x[1], 21.75);
  near(y[1], 22.25);
  near(x[x.size() - 2], 174.);
  near(y[y.size() - 1], 77.25);
  rejects([&] { p.maps(x.data(), y.data(), x.size() - 1); });
  rejects([&] { Projection({0, 0, 40, 0, 1, 0}).maps(x.data(), y.data(), x.size()); });
  rejects([&] { Projection({0, 0, 0, 0, 8, 0}); });
  rejects([&] { Projection({60, 0, 0, 0, 1, 0}); });
  static std::array<float, tiles::samples * channels> a{}, b{};
  for (int j = 0; j < tiles::samples; ++j) {
    a[3*j] = 3;
    a[3*j+1] = b[3*j+1] = 2;
    a[3*j+2] = b[3*j+2] = 1;
  }
  auto t = tiles::accumulate(p, a.data(), b.data(), a.size(), 3., true, true);
  near(t.normal.sum, tiles::samples * .5);
  near(t.normal.rhs[2], tiles::samples * 3.);
  near(t.normal.gram[2][2], tiles::samples * 2.);
  near(t.median_abs, 3.);
  near(t.deviation, 0.);
  near(t.texture_xx, tiles::samples * 4.);
  rejects([&] { tiles::accumulate(p, nullptr, b.data(), a.size(), 3., true, true); });
  rejects([&] { tiles::accumulate(p, a.data(), b.data(), a.size(), 0., true, true); });
  a.back() = std::numeric_limits<float>::infinity();
  rejects([&] { tiles::accumulate(p, a.data(), b.data(), a.size(), 3., true, true); });
}
}  // namespace

int main() {
  stereo_plane();
  static std::array<float, elements> values{};
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      auto j = channels * (width * y + x);
      values[j] = .5f * x + y;
      values[j + 1] = .5f;
      values[j + 2] = 1.f;
    }
  }
  Grid g(values.data(), values.size());
  Vector point{0, 0, 1};
  Vector zero{0, 0, 0};
  Matrix eye{Vector{1,0,0},Vector{0,1,0},Vector{0,0,1}};
  const double grey = cx * .5 + cy;
  g.append(point, grey);
  const auto center = project(point, zero);
  near(Footprint(g, center).sample(0), grey);
  near(Footprint(g, {10.023, 5., 0, 0, 1}).sample(0), 10.015625);
  near(Footprint(g, {10.015625, 5., 0, 0, 1}).sample(0), 10.);
  near(error(g, zero, 1), 0.);
  near(error(g, {0, 0, -1}, 1), .65);
  near(error(g, {0, 0, -.75}, 1), 0.);
  near(error(g, {0, 0, -.75001}, 1), .65);
  near(error(g, {0, 6./focal, 0}, 1), .2);
  Linearization out;
  linearize(g, eye, {0, 0, -.75}, 1., false, out);
  require(out.used == 0, "near plane excluded during refinement");
  g.append({0,0,-0.5}, 0.);
  linearize(g, eye, zero, 1., false, out);
  require(out.used == 1, "behind camera");
  near(out.residual[0], 0);
  near(out.jacobian[0], 54.5);
  near(out.jacobian[1], 109);
  near(out.jacobian[2], 0);
  near(out.jacobian[3], -grey);
  linearize(g, eye, {0, 1./focal, 0}, 1.1, true, out);
  near(out.residual[0], grey - 1.1 * (grey + 1.));
  near(out.jacobian[0], -1.1 * 54.5);
  near(out.jacobian[1], -1.1 * 109);
  near(out.jacobian[2], 1.1);
  near(out.jacobian[3], -grey - 1.);
  rejects([&] { Grid(nullptr, elements); });
  rejects([&] { Grid(values.data(), elements - 1); });
  rejects([&] { g.append(point, std::numeric_limits<double>::quiet_NaN()); });
  rejects([&] { Footprint(g, {0., 60., 0., 0., 1.}); });
  rejects([&] { Footprint(g, center).sample(3); });
  while (g.size < maximum) g.append(point, 10.);
  rejects([&] { g.append(point, 10.); });
  linearize(g, eye, zero, .9, false, out);
  require(out.used == maximum - 1, "skipped valid grid rows");
  std::cout << "registration boundaries and derivatives passed\n";
}
