// Host-only timing test. No ROS graph, external writer or device I/O.
#include "trial.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <chrono>
#include <stdexcept>
#include <thread>

namespace py = pybind11;
namespace {
using namespace timing;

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
