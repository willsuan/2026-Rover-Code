#include "motion.hpp"

#include <iostream>
#include <limits>

using namespace motion;

template <class Action>
void rejects(Action action) {
  try {
    action();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("accepted invalid input");
}

int main() {
  for (int i = -1200000; i <= 1200000; ++i) {
    const auto x = 0.00001f * i;
    check(std::abs(Rational::tanh(x) - std::tanh(double(x))) < 3e-7, "activation");
    check(std::abs(Rational::tanh(x)) <= 1, "activation bound");
  }
  Calibration c;
  c.limited.tau = 0.2;
  c.limited.delay = 3;
  c.nominal.coefficients[0][0] = 2;
  c.nominal.coefficients[1][2] = 2;
  Weights w;
  Predictor<> p(w, c);
  Query q;
  const auto zero = p(q);
  for (auto v : zero.pose) check(v == Triple{}, "zero equilibrium");

  q.plan.fill({1, 1});
  const auto straight = p(q);
  check(std::abs(straight.pose.back()[0] - 2.0) < 1e-12, "straight line");
  check(straight.pose.back()[1] == 0 && straight.pose.back()[2] == 0, "no drift");
  check(straight.wheel[3][1] == 0 && std::abs(straight.wheel[4][1] - 0.05) < 1e-7,
        "hold delay and rate limit");
  q.plan.fill({0, 2});
  const auto curve = p(q);
  auto end = curve.pose.back();
  check(std::abs(end[0] - std::sin(2.0)) < 1e-12 &&
        std::abs(end[1] + std::cos(2.0) - 1.0) < 1e-12 &&
        std::abs(end[2] - 2.0) < 1e-12, "body integration");
  q.plan[39][1] = -8;
  const auto fork = p(q);
  for (int i = 0; i < 39; ++i) check(curve.pose[i] == fork.pose[i], "prefix");
  check(curve.pose[39] != fork.pose[39], "last command");

  w.head.bias[0] = 1;
  const auto trained = Predictor<>(w,c);
  check(trained(Query{}).pose == zero.pose, "stationary residual");
  check(trained(q).pose != p(q).pose, "active residual");
  q.initial[0] = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { p(q); });
  q.initial[0] = 0;
  q.plan[39][1] = 101;
  rejects([&] { p(q); });
  c.limited.delay = Steps;
  rejects([&] { Predictor<> bad(w, c); });
  c.limited.delay = 0;
  c.domain = -1;
  rejects([&] { Predictor<> bad(w, c); });
  w.input.weight[8][91] = std::numeric_limits<float>::infinity();
  c.domain = 0;
  rejects([&] { Predictor<> bad(w, c); });
  std::cout << "passed analytic trajectories, prefix, equilibrium and invalid inputs\n";
}
