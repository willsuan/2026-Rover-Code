// Common workload for the two disconnected, host-only timing experiments.
#pragma once

#include "device.hpp"

#include <stdexcept>
#include <time.h>

namespace timing {
using namespace lease_v3;
constexpr Time ms = 1000000;

inline Time monotonic_ns() {
  timespec t{};
#ifdef __APPLE__
  constexpr auto clock = CLOCK_UPTIME_RAW;
#else
  constexpr auto clock = CLOCK_MONOTONIC;
#endif
  if (clock_gettime(clock, &t)) throw std::runtime_error("clock unavailable");
  return static_cast<Time>(t.tv_sec) * 1000000000 + t.tv_nsec;
}

inline Time pause_ns(Time remaining) {
  // Same staged waits as load_replay.py, with no priority or affinity change.
  if (remaining > 35 * ms) return remaining - 18 * ms;
  if (remaining > 1200000) return remaining * 3 / 5;
  return std::min<Time>(remaining, 480000);
}

inline bool trial(Time slot) {
  const auto session = static_cast<std::uint64_t>(slot + 1);
  const auto request = static_cast<int>(slot % 1601) - 800;
  const Contract grant{session, 1, 1, 2, 100, 500, 0, 1, 0, 600};
  const auto ack = encode({Kind::ack, session, 1, 1, 1, 115, 150, 0, 0, 2});
  const auto drive = encode({Kind::drive, session, 1, 1, 2, 135, 150, request, 0, 2});
  if (!ack || !drive) return false;
  const auto peer = decode(*ack);
  const auto intent = decode(*drive);
  if (!peer || !intent || peer->kind != Kind::ack || intent->kind != Kind::drive) return false;
  const auto first = grant.deadline(*peer, 120, 0, 0);
  const auto source = grant.deadline(*intent, 140, 1, 120);
  Device device;
  if (!first || !source || !device.arm(120, 1, 500, *first)) return false;
  const Write w{intent->generation, intent->sequence, intent->mm_s, intent->mrad_s,
                std::min<Time>(180, *source), *source, 140};
  const auto r = device.apply(140, w);
  return r.eligible() && r.mm_s == request && r.expires == 180 &&
         device.read(180).state == State::expired;
}
}  // namespace timing
