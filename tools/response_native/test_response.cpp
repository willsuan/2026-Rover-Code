#include "decoder.hpp"

#include <iostream>
#include <limits>
#include <random>

using namespace camera_response;

namespace {
template <class Run>
void rejected(Run run) {
  try {
    run();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::logic_error("invalid input accepted");
}

void close(const Buffer &x, const Buffer &y, float tolerance) {
  require(x.size() == y.size(), "result length");
  for (std::size_t i = 0; i < x.size(); ++i)
    require(std::abs(x[i] - y[i]) <= tolerance, "changed prediction");
}

void prefix_test() {
  Buffer inputs(4 * 6 * Basis);
  inputs[(6 + 2) * Basis] = 1.f;
  inputs[(12 + 2) * Basis] = -1.f;
  inputs[(18 + 2) * Basis] = -1.f;
  inputs[(18 + 5) * Basis + 7] = 0.02f;
  Prefix p(inputs, 4, 6, true);
  // Two singletons before splitting, then 3+3+3+4 unique states.
  require(p.rows == 15 && p.lookup[3] != p.lookup[9] &&
              p.lookup[16] == p.lookup[22] && p.lookup[17] != p.lookup[23],
          "prefix or parent mismatch");
  require(Prefix(inputs, 4, 6, false).rows == 24, "unexpected reuse");
  inputs[0] = std::numeric_limits<float>::infinity();
  rejected([&] { Prefix x(inputs, 4, 6, true); });
  rejected([&] { Prefix x(inputs, 16, 6, true); });
  rejected([&] { Prefix x(inputs, MaxPlans + 1, 1, true); });
  rejected([&] { Prefix x(inputs, 1, 0, false); });
}

void math_test() {
  Parameters p;
  std::mt19937 rng(38293);
  auto fill = [&](auto &array, float scale) {
    for (auto &x : array) x = std::uniform_real_distribution<float>(-scale, scale)(rng);
  };
  auto layer = [&](auto &v) {
    fill(v.weight, .12f);
    fill(v.bias, .04f);
  };
  layer(p.read);
  layer(p.retain);
  layer(p.seed);
  layer(p.input);
  layer(p.constant);
  layer(p.recurrent);
  layer(p.project);
  layer(p.output);
  Decoder<motion::Standard> reference(p);
  Decoder<motion::Rational> fast(p);
  Buffer history(2 * Past * Basis), stats(2 * Basis);
  fill(history, 2.0f);
  fill(stats, 4.0f);
  auto a = reference.condition(history, stats);
  auto b = fast.condition(history, stats);

  for (int n : {1, 3, 21, 48, MaxPlans}) {
    for (int t : {1, 20, MaxSteps}) {
      Buffer plan(n * t * Basis);
      fill(plan, 1.15f);
      for (int i = 1; i < n; ++i)
        std::copy_n(plan.data(), (i % (t + 1)) * Basis, &plan[i * t * Basis]);
      auto full = reference.forecast(a, plan, n, t, false);
      auto shared = reference.forecast(a, plan, n, t, true);
      auto accelerated = fast.forecast(b, plan, n, t, true);
      require(shared.distinct <= full.distinct && full.distinct == n * t,
              "node count");
      require(shared.distinct == accelerated.distinct, "math affected tree");
      close(full.mirrored, shared.mirrored, 3.e-6f);
      close(full.mirrored, accelerated.mirrored, 3.e-6f);
    }
  }
  p.output.weight[0] = std::numeric_limits<float>::quiet_NaN();
  rejected([&] { Decoder<motion::Standard> invalid(p); });
  history[0] = 4.5f;
  rejected([&] { fast.condition(history, stats); });
  rejected([&] { fast.condition({}, stats); });
}
}  // namespace

int main() {
  prefix_test();
  math_test();
  std::cout << Backend << " recurrent checks passed\n";
}
