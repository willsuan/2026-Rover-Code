#include "registration.hpp"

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
}  // namespace

int main() {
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
