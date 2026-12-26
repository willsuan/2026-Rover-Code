// A shared history and an ordered menu of proposals. The stack contains only
// the current path. It is destroyed before another history can be observed.
#pragma once

#include "residual.hpp"
#include <cstring>
#include <numeric>
#include <vector>

namespace transfer {
struct Path {
  Triple estimate{};
  Triple prior{};
  double disagreement = 0;
};

struct State {
  Triple filter{};
  Triple average{};
  Triple prior{};
  std::array<Hidden, Seeds> hidden{};
  std::array<Triple, Seeds> position{};
};

struct Report {
  std::vector<Path> paths;
  int updates = 0;
};

template <class Math> class Ensemble {
  const Fit fit_;
  const std::array<Weights, Seeds> weights_;
  const bool odometry_;

  void step(const Inputs &effort, int t, const State &last, State &out) const {
    const auto bank = fit_.impulse(effort, t);
    out.filter = odometry_ ? fit_.next(effort, t, last.filter) : bank;
    Triple prior{};
    Proposal proposal{};
    for (int j = 0; j < 3; ++j) {
      auto u = effort[Past + t - 2 * j].request;
      proposal[2 * j] = static_cast<float>(u[0]);
      proposal[2 * j + 1] = static_cast<float>(u[1]) / 2.f;
      prior[j] = std::clamp(out.filter[j], -Limit[j], Limit[j]);
      const float scale = j == 1 ? .12f : 1.f;
      proposal[6 + j] = static_cast<float>(prior[j]) / scale;
      proposal[9 + j] = static_cast<float>(bank[j]) / scale;
    }
    out.prior = advance(last.prior, prior);
    Triple sum{};
    for (int k = 0; k < Seeds; ++k) {
      Triple v = Residual<Math>::predict(weights_[k], last.hidden[k], proposal,
                                         prior, out.hidden[k]);
      out.position[k] = advance(last.position[k], v);
      for (int j = 0; j < 3; ++j)
        sum[j] += v[j];
    }
    for (auto &v : sum)
      v /= Seeds;
    out.average = advance(last.average, sum);
  }

  static Path summary(const State &state) {
    double d = 0;
    for (const auto &p : state.position) {
      const double x = p[0] - state.average[0], y = p[1] - state.average[1];
      d += x * x + y * y;
    }
    Path point{wrapped(state.average), wrapped(state.prior),
               std::sqrt(d / Seeds)};
    for (double v : point.estimate)
      bounded(v, 10);
    bounded(point.disagreement, 10);
    return point;
  }

public:
  Ensemble(const Fit &fit, const std::array<Weights, Seeds> &weights,
           bool odometry)
      : fit_(fit), weights_(weights), odometry_(odometry) {
    fit_.validate();
    for (const auto &w : weights_)
      w.validate();
  }

  Report forecast(const History &history, const std::vector<double> &plans,
                  int count, int steps, bool share) const {
    check(count > 0 && count <= Plans && steps > 0 && steps <= Horizon,
          "proposal size");
    check(plans.size() == static_cast<std::size_t>(2 * steps * count),
          "proposal length");
    std::array<State, Horizon + 1> state{};
    Inputs effort{};
    for (int t = 0; t < Past; ++t) {
      const auto &p = history[t];
      for (double v : p)
        bounded(v, 100.);
      effort[t].set(p[0], p[1]);
    }
    if (odometry_)
      state[0].filter = fit_.initial(history);
    for (int k = 0; k < Seeds; ++k)
      state[0].hidden[k] =
          Residual<Math>::seed(weights_[k], history, odometry_);
    std::array<int, Plans> order{};
    std::iota(order.begin(), order.begin() + count, 0);
    auto row = [&](int i) { return plans.data() + 2 * steps * i; };
    if (share && count > 1) {
      std::sort(order.begin(), order.begin() + count, [&](int a, int b) {
        return std::memcmp(row(a), row(b), steps * 2 * sizeof(double)) < 0;
      });
    }
    Report result;
    result.paths.resize(count * steps);
    for (int rank = 0; rank < count; ++rank) {
      const int i = order[rank];
      int t = 0;
      if (rank && share) {
        const int prev = order[rank - 1];
        while (t < steps && std::memcmp(row(prev) + 2 * t, row(i) + 2 * t,
                                        2 * sizeof(double)) == 0) {
          result.paths[i * steps + t] = result.paths[prev * steps + t];
          ++t;
        }
      }
      for (; t < steps; ++t) {
        effort[Past + t].set(row(i)[2 * t], row(i)[2 * t + 1]);
        step(effort, t, state[t], state[t + 1]);
        result.paths[i * steps + t] = summary(state[t + 1]);
        ++result.updates;
      }
    }
    return result;
  }
};
} // namespace transfer
