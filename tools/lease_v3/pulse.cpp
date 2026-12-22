// Host-only timing test. No ROS graph, external writer or device I/O.
#include "device.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <time.h>

namespace py = pybind11;
namespace {
using namespace lease_v3;
constexpr Time ms = 1000000;

Time monotonic_ns() {
  timespec t{};
#ifdef __APPLE__
  constexpr auto clock = CLOCK_UPTIME_RAW;
#else
  constexpr auto clock = CLOCK_MONOTONIC;
#endif
  if (clock_gettime(clock, &t)) throw std::runtime_error("clock unavailable");
  return static_cast<Time>(t.tv_sec) * 1000000000 + t.tv_nsec;
}

Time pause_ns(Time remaining) {
  // Same staged waits as load_replay.py, with no priority or affinity change.
  if (remaining > 35 * ms) return remaining - 18 * ms;
  if (remaining > 1200000) return remaining * 3 / 5;
  return std::min<Time>(remaining, 480000);
}

bool trial(Time slot) {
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

py::array_t<Time> collect(Time t0, int period_ms, int count) {
  const Time start = monotonic_ns();
  if (t0 < start - 5 * 1000000000LL || t0 > start + 10 * 1000000000LL ||
      (period_ms != 10 && period_ms != 20) || count < 1 || count > 720000)
    throw std::invalid_argument("test bounds");
  py::array_t<Time> trace({count, 4});
  auto rows = trace.mutable_unchecked<2>();
  const Time period = period_ms * ms;
  Time slot = 0;
  int n = 0;
  {
    py::gil_scoped_release release;
    while (slot < count) {
      const Time due = t0 + slot * period;
      Time now = monotonic_ns();
      while (now < due) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(pause_ns(due - now)));
        now = monotonic_ns();
      }
      slot = std::max(slot, (now - t0) / period);
      if (slot >= count) break;
      const bool ok = trial(slot);
      const Time end = monotonic_ns();
      rows(n, 0) = slot;
      rows(n, 1) = now - t0;
      rows(n, 2) = end - t0;
      rows(n, 3) = ok ? 1 : 0;
      ++n;
      ++slot;
    }
  }
  // Copy out only rows that were actually measured.
  trace.resize({n, 4});
  return trace;
}
}  // namespace

PYBIND11_MODULE(_rover_pulse, m) {
  m.def("monotonic_ns", &monotonic_ns);
  m.def("collect", &collect);
  m.def("trial", [](int slot) {
    if (slot < 0 || slot > 720000) throw std::invalid_argument("test slot");
    return trial(slot);
  });
}
