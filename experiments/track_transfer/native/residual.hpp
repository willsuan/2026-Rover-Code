// Three immutable GRU residuals. The training-only target and prediction head
// do not contribute to physical outputs and are deliberately absent.
#pragma once

#include "prior.hpp"

namespace transfer {
using motion::Affine;
using motion::Vector;
using Hidden = Vector<32>;
using Proposal = Vector<12>;

struct Weights {
  Affine<30, 48> sense;
  Affine<48, 24> local;
  Vector<24> gain{};
  Vector<24> bias{};
  Affine<24, 12> project;
  Affine<44, 48> encode;
  Affine<48, 32> start;
  Affine<12, 96> request;
  Affine<32, 96> hidden;
  Affine<44, 32> read;
  Affine<32, 3> rate;

  void validate() const {
    sense.validate();
    local.validate();
    for (float v : gain)
      bounded(v, 100);
    for (float v : bias)
      bounded(v, 100);
    project.validate();
    encode.validate();
    start.validate();
    request.validate();
    hidden.validate();
    read.validate();
    rate.validate();
  }
};

template <typename Math> struct Residual {
  static float gate(float x) { return .5f + .5f * Math::tanh(.5f * x); }

  template <std::size_t N>
  static std::array<float, N> silu(std::array<float, N> x) {
    for (float &v : x)
      v *= gate(v);
    return x;
  }

  static Hidden seed(const Weights &w, const History &h, bool odometry) {
    Vector<44> inputs{};
    constexpr float scale[] = {.85f, .16f, 1.f, .10f, .12f, 1.f};
    for (int k = 0; k < 2; ++k) {
      Vector<30> group{};
      for (int j = 0; j < 5; ++j) {
        for (int c = 0; c < 6; ++c) {
          float v = static_cast<float>(h[5 * k + j][2 + c]);
          if (c < 3 && !odometry)
            v = 0;
          group[6 * j + c] = std::clamp(v / scale[c], -3.f, 3.f);
        }
      }
      auto x = w.local(silu(w.sense(group)));
      float mean = 0;
      for (float v : x)
        mean += v;
      mean /= 24.f;
      float sum = 0;
      for (float v : x)
        sum += (v - mean) * (v - mean);
      const float inv = 1.f / std::sqrt(sum / 24.f + 1.e-5f);
      for (int i = 0; i < 24; ++i)
        x[i] = (x[i] - mean) * inv * w.gain[i] + w.bias[i];
      const auto z = w.project(x);
      std::copy(z.begin(), z.end(), inputs.begin() + 12 * k);
    }
    for (int j = 0; j < Past; ++j) {
      inputs[24 + 2 * j] = static_cast<float>(h[j][0]);
      inputs[25 + 2 * j] = static_cast<float>(h[j][1]);
    }
    Hidden out = w.start(silu(w.encode(inputs)));
    for (float &v : out)
      v = Math::tanh(v);
    return out;
  }

  static Triple predict(const Weights &w, const Hidden &prev, const Proposal &u,
                        const Triple &prior, Hidden &next) {
    const auto a = w.request(u);
    const auto b = w.hidden(prev);
    Vector<44> joined{};
    for (int j = 0; j < 32; ++j) {
      const float reset = gate(a[j] + b[j]);
      const float retain = gate(a[j + 32] + b[j + 32]);
      const float candidate = Math::tanh(a[j + 64] + reset * b[j + 64]);
      next[j] = candidate + retain * (prev[j] - candidate);
      joined[j] = next[j];
    }
    std::copy(u.begin(), u.end(), joined.begin() + 32);
    const auto y = w.rate(silu(w.read(joined)));
    constexpr float multiplier[] = {.30f, .12f, .38f};
    Triple velocity{};
    for (int j = 0; j < 3; ++j) {
      float bound = static_cast<float>(Limit[j]);
      float v = static_cast<float>(prior[j]) + multiplier[j] * Math::tanh(y[j]);
      velocity[j] = std::clamp(v, -bound, bound);
    }
    return velocity;
  }
};
} // namespace transfer
