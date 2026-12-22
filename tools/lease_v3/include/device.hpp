// Independent offline model of endpoint expiry. No drivers or transport.
#pragma once

#include "lease_v3.hpp"

namespace lease_v3 {

// Anchor with a qualified device-local time. The caller must observe the
// counter more often than every 2^31 ms. A whole missed wrap is unknowable.
class MillisecondCounter {
 public:
  MillisecondCounter(std::uint32_t raw, Time at) : last_(raw), at_(at) {
    if (at < 0 || at > max_time) at_ = -1;
  }

  [[nodiscard]] Time sample(std::uint32_t raw) {
    const std::uint32_t elapsed = raw - last_;
    if (at_ < 0 || elapsed >= 0x80000000U || at_ > max_time - elapsed)
      return at_ = -1;  // permanent fault, invalid time propagates to read()
    last_ = raw;
    return at_ += elapsed;
  }

 private:
  std::uint32_t last_;
  Time at_;
};

enum class State { boot, await_input, eligible, expired, rejected, clock_fault, inhibited };

struct Readback {
  State state = State::boot;
  std::uint32_t generation = 0, sequence = 0;
  int mm_s = 0, mrad_s = 0;
  Time expires = 0;

  [[nodiscard]] bool eligible() const { return state == State::eligible; }
};

// Trusted, internal result of the upstream policy. Never accept this as
// untrusted wire data or construct a write by reusing a readback. All three
// times are absolute and expressed on the qualified local device clock.
struct Write {
  std::uint32_t generation, sequence;
  int mm_s, mrad_s;
  Time expires, source_expires, issued;
};

class Device {
 public:
  [[nodiscard]] Readback read(Time now) {
    if (fault_ || now < 0 || now > max_time || now < last_) {
      fault_ = true;
      return clear(State::clock_fault);
    }
    last_ = now;
    if (generation_ && now >= (output_.eligible() ? output_.expires : first_by_))
      return clear(State::expired);
    return output_;
  }

  void inhibit() { clear(fault_ ? State::clock_fault : State::inhibited); }

  // A local acknowledgement supplies this window. A write cannot arm.
  [[nodiscard]] bool arm(Time now, std::uint32_t generation, Time closes, Time first_by) {
    (void)read(now);
    if (fault_ || generation_ || generation <= highest_ || closes <= now ||
        closes > max_time || first_by <= now || first_by > std::min(now + 150, closes))
      return false;
    armed_ = now;
    closes_ = closes;
    first_by_ = first_by;
    highest_ = generation_ = generation;
    output_ = {State::await_input};
    return true;
  }

  [[nodiscard]] Readback apply(Time now, const Write& w) {
    const auto prior = read(now);  // expire before considering a refresh
    if (fault_) return prior;
    const bool same = w.sequence == prior.sequence && w.source_expires == source_expires_ &&
                      w.mm_s == prior.mm_s && w.mrad_s == prior.mrad_s;
    if (!generation_ || w.generation != generation_ || !w.sequence ||
        !(w.sequence > prior.sequence || same) || w.issued < armed_ ||
        w.issued <= issued_ || w.issued > now ||
        w.source_expires > std::min(closes_, w.issued + 150) ||
        w.expires <= now || w.expires > std::min(w.issued + 40, w.source_expires) ||
        w.mm_s < -1200 || w.mm_s > 1200 || w.mrad_s < -1800 || w.mrad_s > 1800)
      return clear(State::rejected);
    issued_ = w.issued;
    source_expires_ = w.source_expires;
    output_ = {State::eligible, w.generation, w.sequence, w.mm_s, w.mrad_s, w.expires};
    return output_;
  }

 private:
  Readback clear(State state) {
    generation_ = 0;
    output_ = {state};
    return output_;
  }

  Readback output_;
  Time source_expires_ = 0, issued_ = -1, last_ = -1, armed_ = 0, closes_ = 0, first_by_ = 0;
  std::uint32_t generation_ = 0, highest_ = 0;
  bool fault_ = false;
};
}  // namespace lease_v3
