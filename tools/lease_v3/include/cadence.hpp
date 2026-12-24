// Host-only eligibility experiment with no transport or actuator API.
#pragma once

#include "device.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace cadence {
using lease_v3::Time;
constexpr Time ms = 1'000'000;
constexpr Time base = 1000;
constexpr Time first_by = 130;
constexpr Time intent_ms = 150;
constexpr Time coverage_ms = 100;
constexpr Time lease_ms = 40;
constexpr Time spacing = 10 * ms;
constexpr Time phase = 5 * ms;

// Every time in an event is in nanoseconds from one shared origin.
// source and sensor refer to the original observation, never its receipt.
struct Review {
  Time slot, begin, issue, ready, last, source, generation, sensor, acquisition, veto;

  [[nodiscard]] bool present() const { return source >= 0 && sensor >= 0; }

  [[nodiscard]] Time source_end(Time end) const {
    return std::min(generation / ms + intent_ms, end);
  }

  [[nodiscard]] Time deadline(Time end) const {
    return std::min({issue / ms + lease_ms, acquisition / ms + coverage_ms, source_end(end)});
  }
};

enum class Mode : unsigned { on_input, even, every };
enum class Fault : unsigned { none, expired, rejected, veto, terminal };

inline int synthetic_value(Time slot) { return static_cast<int>(slot % 1601) - 800; }

struct Outcome {
  Time accepted = 0;
  Time slot = -1;
  Time expires = first_by;
  Fault reason = Fault::none;
};

class Monitor {
 public:
  Monitor(Mode mode, Time end) : mode_(mode), end_(end) {
    if (end < 1000 || end > 14'400'000 ||
        !device_.arm(base - 10, 1, base + end, base + first_by))
      throw std::invalid_argument("test interval");
  }

  void observe(const Review& r, Time received) {
    if (outcome_.reason != Fault::none) return;
    // Veto is independent of cadence. Nothing consumed after a fault
    // can restart this generation or overwrite the recorded cause.
    if (r.veto) return reject(r.slot, Fault::veto);
    if (!r.present() || (mode_ == Mode::even && r.slot % 2 != 0) ||
        (mode_ == Mode::on_input && source_ == r.source))
      return;
    const auto now = base + received / ms;
    if (device_.read(now).state == lease_v3::State::expired)
      return reject(r.slot, Fault::expired);
    const lease_v3::Write write{
        1, static_cast<std::uint32_t>(2 + r.source / 5), synthetic_value(r.source), 0,
        base + r.deadline(end_), base + r.source_end(end_), base + r.issue / ms};
    const auto state = device_.apply(now, write);
    if (!state.eligible()) return reject(r.slot, Fault::rejected);
    if (state.sequence != write.sequence || state.mm_s != write.mm_s ||
        state.expires != write.expires || state.mrad_s)
      throw std::runtime_error("unexpected readback");
    source_ = r.source;
    ++outcome_.accepted;
    outcome_.expires = state.expires - base;
  }

  [[nodiscard]] Outcome finish() {
    // No renewal is expected at the trial boundary itself. If eligibility
    // would end sooner, record the missing tail even with no further input.
    if (outcome_.reason == Fault::none && outcome_.expires < end_)
      reject(-1, Fault::terminal);
    return outcome_;
  }

 private:
  void reject(Time slot, Fault reason) {
    device_.inhibit();
    outcome_.slot = slot;
    outcome_.reason = reason;
  }

  Mode mode_;
  Time end_;
  Time source_ = -1;
  lease_v3::Device device_;
  Outcome outcome_;
};

struct Family {
  explicit Family(Time end)
      : devices{{Monitor(Mode::on_input, end), Monitor(Mode::even, end), Monitor(Mode::every, end)}} {}
  std::array<Monitor, 3> devices;

  void observe(const Review& r, Time received) {
    for (auto& m : devices) m.observe(r, received);
  }
};
}  // namespace cadence
