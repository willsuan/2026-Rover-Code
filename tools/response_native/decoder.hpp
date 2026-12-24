#pragma once

#include "prefix.hpp"
#include "../world_native/motion.hpp"

namespace camera_response {
struct Parameters {
  Layer<Basis, Gates> read;
  Layer<Width, Gates> retain;
  Layer<Width + Basis, Width> seed;
  // The first 14 input columns change per tick. The other 48 columns
  // multiply the initial state, fixed for all proposals and all ticks.
  Layer<Basis, Gates> input;
  Layer<Width, Gates> constant;
  Layer<Width, Gates> recurrent;
  Layer<Width + Basis, Width> project;
  Layer<Width, 3> output;

  void validate() const {
    read.validate();
    retain.validate();
    seed.validate();
    input.validate();
    constant.validate();
    recurrent.validate();
    project.validate();
    output.validate();
  }
};

struct Condition {
  std::array<float, 2 * Width> state{};
  std::array<float, 2 * Gates> bias{};
};

struct Result {
  Buffer mirrored;
  int distinct;
};

template <class Math>
inline float sigmoid(float v) {
  return .5f + .5f * Math::tanh(.5f * v);
}

template <class Math>
void advance(const float *u, const float *q, const float *last, float *out) {
  // Gate order and placement of the hidden bias follow torch.nn.GRU.
  for (int j = 0; j < Width; ++j) {
    const float reset = sigmoid<Math>(u[j] + q[j]);
    const float retain = sigmoid<Math>(u[Width + j] + q[Width + j]);
    const float v = Math::tanh(u[2 * Width + j] + reset * q[2 * Width + j]);
    out[j] = v + retain * (last[j] - v);
  }
}

template <class Math>
class Decoder {
  const Parameters p_;

 public:
  explicit Decoder(const Parameters &params) : p_(params) { p_.validate(); }

  Condition condition(const Buffer &history, const Buffer &meta) const {
    require(history.size() == 2 * Past * Basis && meta.size() == 2 * Basis,
            "one reflected history and statistics required");
    finite(history, 4.f);
    finite(meta, 5.f);
    std::array<float, 2 * Past * Gates> drive;
    std::array<float, 2 * Width> last{};
    std::array<float, 2 * Gates> recurrent;
    std::array<float, 2 * (Width + Basis)> final;
    p_.read.apply(2 * Past, history.data(), drive.data());
    for (int i = 0; i < Past; ++i) {
      p_.retain.apply(2, last.data(), recurrent.data());
      for (int side = 0; side < 2; ++side) {
        float *state = last.data() + side * Width;
        advance<Math>(&drive[(side * Past + i) * Gates], &recurrent[side * Gates],
                      state, state);
      }
    }
    for (int s = 0; s < 2; ++s) {
      float *row = &final[s * (Width + Basis)];
      std::copy_n(&last[s * Width], Width, row);
      std::copy_n(&meta[s * Basis], Basis, row + Width);
    }
    Condition out;
    p_.seed.apply(2, final.data(), out.state.data());
    for (auto &x : out.state) x = Math::tanh(x);
    p_.constant.apply(2, out.state.data(), out.bias.data());
    finite(out.state, 1.f);
    return out;
  }

  Result forecast(const Condition &context, const Buffer &input, int n, int t,
                  bool share) const {
    const Prefix map(input, n, t, share);
    const int m = map.rows * 2;
    Buffer features(m * Basis);
    Buffer drive(m * Gates);
    Buffer state(m * Width);
    Buffer last(2 * n * Width);
    Buffer recurrent(2 * n * Gates);
    Buffer project(m * (Width + Basis));
    Buffer active(m * Width);
    Buffer all(m * 3);

    for (int j = 0; j < map.rows; ++j) {
      const float *x = &input[map.representative[j] * Basis];
      for (int side = 0; side < 2; ++side) {
        float *dest = &features[(2 * j + side) * Basis];
        for (int k = 0; k < Basis; ++k) dest[k] = x[k ^ side];
      }
    }
    p_.input.apply(m, features.data(), drive.data());
    for (int step = 0; step < t; ++step) {
      const int first = map.offset[step];
      const int count = map.offset[step + 1] - first;
      for (int k = 0; k < count; ++k) {
        const int parent = map.parent[first + k];
        const float *prev = parent < 0 ? context.state.data() : &state[2 * parent * Width];
        std::copy_n(prev, 2 * Width, &last[2 * k * Width]);
      }
      p_.recurrent.apply(2 * count, last.data(), recurrent.data());
      for (int k = 0; k < 2 * count; ++k) {
        const int i = 2 * first + k;
        const float *static_input = &context.bias[(k % 2) * Gates];
        float *u = &drive[i * Gates];
        for (int j = 0; j < Gates; ++j) u[j] += static_input[j];
        advance<Math>(u, &recurrent[k * Gates], &last[k * Width], &state[i * Width]);
        float *row = &project[i * (Width + Basis)];
        std::copy_n(&state[i * Width], Width, row);
        std::copy_n(&features[i * Basis], Basis, row + Width);
      }
    }
    p_.project.apply(m, project.data(), active.data());
    for (float &x : active) x *= sigmoid<Math>(x);
    p_.output.apply(m, active.data(), all.data());
    Result result{Buffer(2 * n * t * 3), map.rows};
    for (int i = 0; i < n * t; ++i) {
      int j = map.lookup[i];
      for (int side = 0; side < 2; ++side) {
        std::copy_n(&all[(2 * j + side) * 3], 3,
                    &result.mirrored[(i + side * n * t) * 3]);
      }
    }
    finite(result.mirrored, 1.e9f);
    return result;
  }
};
}  // namespace camera_response
