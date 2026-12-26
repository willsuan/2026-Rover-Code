// Offline propagation of the two independent fits in mechanics.py and
// memory.py.
#pragma once

#include "../../../tools/world_native/motion.hpp"

namespace transfer {
using motion::bounded;
using motion::check;
using motion::Pair;
using motion::Triple;

constexpr int Past = 10;
constexpr int Horizon = 20;
constexpr int Plans = 128;
constexpr int Seeds = 3;
constexpr double Dt = 0.10;
constexpr Triple Limit = {1.5, 0.6, 2.2};
using History = std::array<std::array<double, 8>, Past>;

struct Effort {
  Pair request;
  std::array<double, 20> bank;
  std::array<double, 13> plant;

  void set(double v, double r) {
    bounded(v, 10);
    bounded(r, 10);
    request = {v, r};
    constexpr double lengths[] = {.30, .35, .40, .45, .50, .55, .60};
    for (int i = 0; i < 7; ++i) {
      const double s = std::max(1., std::abs(v) + lengths[i] * std::abs(r));
      bank[2 * i] = v / s;
      bank[2 * i + 1] = r / s;
    }
    const double x = bank[6], w = bank[7];
    bank[14] = x * std::abs(x);
    bank[15] = x * std::abs(w);
    bank[16] = w * std::abs(x);
    bank[17] = w * std::abs(w);
    bank[18] = x * w;
    bank[19] = v * w;
    plant = {v,        r,        bank[0],  bank[1],  x,
             w,        bank[12], bank[13], bank[15], bank[14],
             bank[16], bank[17], bank[18]};
  }
};

using Inputs = std::array<Effort, Past + Horizon>;

inline double middle(double a, double b, double c) {
  return std::clamp(c, std::min(a, b), std::max(a, b));
}

struct Fit {
  std::array<int, 3> lag{};
  Triple persistence{};
  std::array<std::array<double, 16>, 3> plant{};
  std::array<std::array<double, 40>, 3> bank{};

  void validate() const {
    for (int j = 0; j < 3; ++j) {
      check(lag[j] >= 0 && lag[j] < Past, "invalid lag");
      check(persistence[j] >= 0 && persistence[j] <= .94,
            "invalid persistence");
      for (double c : plant[j])
        bounded(c, 50);
      for (double c : bank[j])
        bounded(c, 50);
    }
  }

  Triple initial(const History &h) const {
    Triple x{};
    for (int j = 0; j < 2; ++j) {
      const double value = middle(h[7][j + 2], h[8][j + 2], h[9][j + 2]);
      x[j] = std::clamp(value, -Limit[j], Limit[j]);
    }
    x[2] = std::clamp(.7 * h[9][7] + .3 * h[8][7], -Limit[2], Limit[2]);
    Triple state{};
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        state[j] += plant[j][13 + k] * x[k];
    return state;
  }

  Triple next(const Inputs &u, int tick, const Triple &prev) const {
    Triple state{};
    for (int j = 0; j < 3; ++j) {
      const auto &phi = u[Past + tick - lag[j]].plant;
      double steady = 0;
      for (int k = 0; k < 13; ++k)
        steady += phi[k] * plant[j][k];
      const double p = persistence[j];
      state[j] = p * prev[j] + (1 - p) * steady;
    }
    return state;
  }

  Triple impulse(const Inputs &u, int tick) const {
    const auto &now = u[tick + Past].bank;
    std::array<double, 40> row{};
    std::copy(now.begin(), now.end(), row.begin());
    for (int k = 0; k < Past; ++k) {
      row[20 + k] = u[tick + k].bank[6] - now[6];
      row[30 + k] = u[tick + k].bank[7] - now[7];
    }
    Triple out{};
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 40; ++k)
        out[j] += bank[j][k] * row[k];
      out[j] = std::clamp(out[j], -Limit[j], Limit[j]);
    }
    return out;
  }
};

inline Triple advance(const Triple &origin, const Triple &rate) {
  // Recorded increments are expressed in the frame at the beginning of a tick.
  const double c = std::cos(origin[2]), s = std::sin(origin[2]);
  return {origin[0] + Dt * (rate[0] * c - rate[1] * s),
          origin[1] + Dt * (rate[0] * s + rate[1] * c),
          origin[2] + Dt * rate[2]};
}

inline Triple wrapped(Triple pose) {
  pose[2] = std::atan2(std::sin(pose[2]), std::cos(pose[2]));
  return pose;
}
} // namespace transfer
