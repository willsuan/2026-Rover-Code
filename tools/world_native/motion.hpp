// Offline, single-pass replay of the 32-unit rover-motion-gru-1 student.
// All calibration and model parameters are owned by the caller. A query
// never reads prior queries and uses no heap allocations in the hot path.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace motion {

constexpr int Steps = 40;
constexpr int Features = 23;
constexpr int Units = 32;
constexpr double Dt = 0.05;

template <int N> using Vector = std::array<float, N>;
using Pair = std::array<double, 2>;
using Triple = std::array<double, 3>;
using Matrix = std::array<Triple, 9>;

struct Query {
  Pair initial{};                    // left, right [rad/s] measured at t=0
  std::array<Pair, Steps> plan{};    // paired requests, zero-order hold
};

struct Result {
  std::array<Triple, Steps> pose{};  // x, y, yaw after each step [m, m, rad]
  std::array<Pair, Steps> wheel{};   // encoder estimates on input ticks [rad/s]
};

inline void check(bool ok, const char* reason) {
  if (!ok) throw std::invalid_argument(reason);
}

inline void bounded(double v, double limit) {
  check(std::isfinite(v) && std::abs(v) <= limit, "invalid motion value");
}

template <int In, int Out>
struct Affine {
  // Contiguous output channels for independent sums over the input.
  alignas(64) std::array<Vector<Out>, In> weight{};
  Vector<Out> bias{};

  inline Vector<Out> operator()(const Vector<In>& x) const {
    Vector<Out> y = bias;
    for (int i = 0; i < In; ++i) {
      for (int j = 0; j < Out; ++j) y[j] += x[i] * weight[i][j];
    }
    return y;
  }
  void validate() const {
    for (float v : bias) bounded(v, 1e4);
    for (auto& row : weight) for (float v : row) bounded(v, 1e4);
  }
};

struct Weights {
  Affine<Features, Units> initial;
  Affine<Features, 3 * Units> input;
  Affine<Units, 3 * Units> recurrent;
  Affine<Units, Units> hidden;
  Affine<Units, 5> head;

  void validate() const {
    initial.validate();
    input.validate();
    recurrent.validate();
    hidden.validate();
    head.validate();
  }
};

struct Response {
  double scale = 1;
  int delay = 0;
  double tau = 0;
  Matrix coefficients{};

  void validate() const {
    check(scale >= 0.1 && scale < 100 && delay >= 0 && delay < Steps &&
          tau >= 0 && tau <= 2, "response calibration");
    for (const auto& row : coefficients) for (double v : row) bounded(v, 1e4);
  }
  double alpha() const { return tau == 0 ? 1 : -std::expm1(-Dt / tau); }

  Triple twist(const Pair& w) const {
    const double a = (w[0] + w[1]) * (0.5 / scale);
    const double b = (w[1] - w[0]) * (0.5 / scale);
    const double f[] = {a, b, a * std::abs(a), a * std::abs(b),
                        b * std::abs(a), b * std::abs(b), a * b,
                        std::tanh(3 * a), std::tanh(3 * b)};
    Triple result{};
    for (int i = 0; i < 9; ++i) {
      for (int j = 0; j < 3; ++j) result[j] += f[i] * coefficients[i][j];
    }
    return result;
  }
};

struct Calibration {
  int domain = 0;  // channel 16 + domain is the training recording indicator
  double speed = 1, turn = 1;
  Response nominal, limited;
  double rate = 1, cap = 1;
  bool coupled = false;

  void validate() const {
    nominal.validate();
    limited.validate();
    check(domain >= 0 && domain < 6 && speed >= 0.1 && speed <= 20 &&
          turn >= 0.1 && turn <= 20 && limited.tau > 0 &&
          rate > 0 && rate < 1e5 && cap > 0 && cap < 1e4, "motion calibration");
  }
};

inline Triple advance(Triple pose, const Triple& velocity) {
  const double delta = Dt * velocity[2];
  const double half = delta * 0.5;
  const double distance = Dt * (half == 0 ? 1.0 : std::sin(half) / half);
  const double c = std::cos(pose[2] + half) * distance;
  const double s = std::sin(pose[2] + half) * distance;
  return {pose[0] + c * velocity[0] - s * velocity[1],
          pose[1] + s * velocity[0] + c * velocity[1], pose[2] + delta};
}

struct Standard {
  static float tanh(float x) { return std::tanh(x); }
};

// Odd [7/6] Pade approximation on half the argument. Apply the doubling
// identity before dividing, retaining one vectorizable division. Values
// outside the interval are already within one float ulp of saturation.
struct Rational {
  static float tanh(float x) {
    const float y = 0.5f * std::clamp(x, -8.8f, 8.8f);
    const float z = y * y;
    const float p = y * (135135.f + z * (17325.f + z * (378.f + z)));
    const float q = 135135.f + z * (62370.f + z * (3150.f + 28.f * z));
    return std::clamp((2.f * p * q) / (p * p + q * q), -1.f, 1.f);
  }
};

template <class Math = Standard>
class Predictor {
  const Weights parameters_;
  const Calibration c_;
  const double response_, limited_response_;

  inline static float sigmoid(float x) {
    return 0.5f + 0.5f * Math::tanh(0.5f * x);
  }

  inline Vector<5> step(const Vector<Features>& features, Vector<Units>& state) const {
    const auto input = parameters_.input(features);
    const auto recurrent = parameters_.recurrent(state);
    for (int i = 0; i < Units; ++i) {
      const float reset = sigmoid(input[i] + recurrent[i]);
      const float update = sigmoid(input[Units + i] + recurrent[Units + i]);
      const float proposal = Math::tanh(input[2 * Units + i] +
                                       reset * recurrent[2 * Units + i]);
      state[i] = proposal + update * (state[i] - proposal);
    }
    auto hidden = parameters_.hidden(state);
    for (auto& v : hidden) v *= sigmoid(v);
    return parameters_.head(hidden);
  }

 public:
  Predictor(const Weights& w, const Calibration& c)
      : parameters_(w), c_(c), response_(c.nominal.alpha()),
        limited_response_(c.limited.alpha()) {
    c_.validate();
    parameters_.validate();
  }

  Result operator()(const Query& q) const {
    for (double v : q.initial) bounded(v, 100);
    for (const auto& row : q.plan) for (double v : row) bounded(v, 100);

    Result result;
    Triple pose{};
    const double scale = c_.nominal.scale;
    const Triple units{c_.speed, c_.speed, c_.turn};
    const double max_change = c_.rate * Dt;
    auto state = q.initial;
    auto wheel = q.initial;
    double largest = std::max(std::abs(q.initial[0]), std::abs(q.initial[1]));
    Vector<Units> memory{};
    Vector<Features> x{};
    x[16 + c_.domain] = 1;
    x[2] = static_cast<float>(q.initial[0] / scale);
    x[3] = static_cast<float>(q.initial[1] / scale);
    for (int k = 0; k < Steps; ++k) {
      Pair mean = state;
      if (k >= c_.nominal.delay) {
        const auto& goal = q.plan[k - c_.nominal.delay];
        for (int i = 0; i < 2; ++i) {
          const double change = response_ * (goal[i] - state[i]);
          mean[i] = goal[i] - change * (c_.nominal.tau / Dt);
          state[i] += change;
        }
      }
      const auto prior = c_.nominal.twist(mean);
      const auto alternate = c_.limited.twist(wheel);
      for (int i = 0; i < 2; ++i) {
        largest = std::max(largest, std::abs(q.plan[k][i]));
        const double u = q.plan[k][i] / scale;
        const double w = wheel[i] / scale;
        x[i] = static_cast<float>(u);
        x[4 + i] = static_cast<float>(w);
        x[6 + i] = static_cast<float>(u - w);
        x[8 + i] = static_cast<float>(std::abs(u - w));
      }
      Vector<3> base{};
      for (int i = 0; i < 3; ++i) {
        const double a = prior[i] / units[i];
        const double b = alternate[i] / units[i];
        x[10 + i] = static_cast<float>(a);
        x[13 + i] = static_cast<float>(b);
        base[i] = static_cast<float>(0.5 * (a + b));
      }
      x[22] = static_cast<float>(k) / Steps;
      if (k == 0) {
        memory = parameters_.initial(x);
        for (float& v : memory) v = Math::tanh(v);
      }
      const auto correction = step(x, memory);
      const float gate = static_cast<float>(std::min(1.0, 8 * largest / scale));
      Triple twist{};
      for (int i = 0; i < 3; ++i) {
        twist[i] = (base[i] + gate * correction[i]) * static_cast<float>(units[i]);
      }
      pose = advance(pose, twist);
      result.pose[k] = pose;
      for (int i = 0; i < 2; ++i) {
        result.wheel[k][i] = scale * (x[4 + i] + gate * correction[3 + i]);
      }
      if (k >= c_.limited.delay) {
        const auto& goal = q.plan[k - c_.limited.delay];
        const double ratio = std::max(1.0, std::max(std::abs(goal[0]),
                                                   std::abs(goal[1])) / c_.cap);
        for (int i = 0; i < 2; ++i) {
          const double u = c_.coupled ? goal[i] / ratio :
                                          std::clamp(goal[i], -c_.cap, c_.cap);
          const double delta = limited_response_ * (u - wheel[i]);
          wheel[i] += std::clamp(delta, -max_change, max_change);
        }
      }
    }
    return result;
  }
};

}  // namespace motion
