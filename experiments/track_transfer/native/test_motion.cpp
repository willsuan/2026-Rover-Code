#include "ensemble.hpp"
#include <limits>

namespace {
using namespace transfer;

template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("expected a rejection");
}

void filters() {
  Fit f;
  f.lag = {0, 1, 9};
  f.persistence = {.5, .25, 0};
  f.plant[0][0] = 12;
  f.plant[1][1] = .4;
  f.plant[2][1] = .3;
  f.bank[0][20] = 1;
  f.bank[1][30] = 1;
  Inputs u{};
  for (int i = 0; i < Past + 2; ++i)
    u[i].set(0, 0);
  u[0].set(-.5, .1);
  u[1].set(.2, .4);
  u[9].set(.25, .5);
  u[10].set(.5, 0);
  auto a = f.next(u, 0, {});
  // Overshoot is part of internal state and must survive output saturation.
  check(a[0] == 3 && std::abs(a[1] - .15) < 1.e-12 &&
            std::abs(a[2] - .12) < 1.e-12,
        "delayed response");
  check(f.next(u, 1, a)[0] == 1.5, "unclipped previous filter");
  auto b = f.impulse(u, 0);
  check(b[0] == -1 && b[1] == .1, "impulse indexing");
  f.lag[2] = Past;
  rejects([&] { f.validate(); });
}

template <typename Math> void run() {
  Fit f;
  f.plant[0][0] = .7;
  f.plant[2][1] = .6;
  std::array<Weights, Seeds> w{};
  w[1].rate.bias[0] = 1;
  w[2].rate.bias[0] = -1;
  Ensemble<Math> model(f, w, true);
  History h{};
  std::vector<double> u = {.5, 0, .5, 0, .5, 0, .5, 0, .5, 0, .5, 0,
                           .5, 1, .5, 0, .5, 0, .5, 0, .5, 0, .5, 0};
  auto shared = model.forecast(h, u, 3, 4, true);
  auto plain = model.forecast(h, u, 3, 4, false);
  check(shared.updates == 6 && plain.updates == 12, "prefix counts");
  for (int i = 0; i < 12; ++i) {
    const Path &a = shared.paths[i];
    const Path &b = plain.paths[i];
    check(a.estimate == b.estimate && a.prior == b.prior &&
              a.disagreement == b.disagreement,
          "path consistency");
    check(a.disagreement > 0, "lost seed uncertainty");
  }
  check(std::abs(shared.paths[3].estimate[0] - .14) < 1.e-6, "straight line");
  check(shared.paths[7].estimate[1] > 0,
        "rotation occurs on the following tick");
  rejects([&] { model.forecast(h, u, 1, 1, false); });
  rejects([&] { model.forecast(h, u, 129, 1, false); });
  rejects([&] { model.forecast(h, u, 3, 21, false); });
  u.back() = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { model.forecast(h, u, 3, 4, true); });
  u.back() = 11;
  rejects([&] { model.forecast(h, u, 3, 4, false); });
  u.back() = 1;
  h[0][2] = std::numeric_limits<double>::infinity();
  rejects([&] { model.forecast(h, u, 3, 4, true); });
  w[1].rate.bias[1] = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { Ensemble<Math> bad(f, w, true); });
}
} // namespace

int main() {
  filters();
  run<motion::Standard>();
  run<motion::Rational>();
}
