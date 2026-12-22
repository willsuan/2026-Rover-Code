#include "device.hpp"

#include <iostream>
#include <limits>
#include <string>

using namespace lease_v3;

namespace {
int boundary() {
  constexpr auto last = std::numeric_limits<std::uint32_t>::max();
  MillisecondCounter ticks{last - 8, 1234};
  Device sink;
  if (!sink.arm(ticks.sample(last - 8), 2, 1500, 1290)) return 1;
  Write w{2, 2, -1200, 1800, 1275, 1300, 1235};
  if (!sink.apply(ticks.sample(last - 7), w).eligible()) return 2;
  if (!sink.read(ticks.sample(31)).eligible()) return 3;  // wrap to time 1274
  w.issued += 40;
  w.expires = 1300;
  if (sink.apply(ticks.sample(32), w).eligible()) return 4;  // prior deadline
  if (sink.arm(1276, 2, 1500, 1300) || !sink.arm(1276, 3, 1500, 1300)) return 5;
  if (sink.read(ticks.sample(57)).state != State::expired) return 6;
  const auto backwards = ticks.sample(56);
  if (backwards != -1 || ticks.sample(70) != -1 ||
      sink.read(backwards).state != State::clock_fault ||
      sink.arm(1305, 4, 1500, 1400)) return 7;
  MillisecondCounter gap{0, 0}, end{0, max_time - 1}, invalid{0, -2};
  if (gap.sample(0x80000000U) != -1 || end.sample(1) != max_time ||
      end.sample(2) != -1 || invalid.sample(0) != -1) return 8;
  Device edge;
  if (!edge.arm(max_time - 6, last, max_time, max_time)) return 9;
  if (!edge.apply(max_time - 3, {last, last, -2, 3, max_time, max_time, max_time - 5})
           .eligible()) return 10;
  if (edge.read(max_time).eligible() || edge.read(max_time + 1).state != State::clock_fault)
    return 11;
  Device bounds;
  if (!bounds.arm(10, 1, 500, 160)) return 12;
  if (bounds.apply(13, {1, 1, std::numeric_limits<int>::min(), 0, 25, 150, 13}).eligible())
    return 13;
  if (!bounds.arm(14, 2, 500, 99)) return 14;
  if (bounds.apply(15, {2, 1, 1, 0, 150, 160, std::numeric_limits<Time>::max()}).eligible())
    return 15;
  return 0;
}

int compare() {
  std::ios_base::sync_with_stdio(false);
  std::cin.tie(nullptr);
  Device sink;
  Time now{};
  char op{};
  while (std::cin >> op >> now) {
    bool ok = true;
    if (op == 'A') {
      std::uint32_t generation{};
      Time closes{}, first{};
      if (!(std::cin >> generation >> closes >> first)) return 20;
      ok = sink.arm(now, generation, closes, first);
    } else if (op == 'W') {
      Write w{};
      if (!(std::cin >> w.generation >> w.sequence >> w.mm_s >> w.mrad_s >>
            w.expires >> w.source_expires >> w.issued)) return 21;
      (void)sink.apply(now, w);
    } else if (op == 'X') {
      sink.inhibit();
    } else if (op == 'B') {
      sink = Device{};
    } else if (op != 'R') {
      return 22;
    }
    const auto r = sink.read(now);
    std::cout << ok << ' ' << static_cast<int>(r.state) << ' ' << r.generation
              << ' ' << r.sequence << ' ' << r.mm_s << ' ' << r.mrad_s << ' '
              << r.expires << '\n';
  }
  return std::cin.eof() ? 0 : 23;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) return boundary();
  if (argc == 2 && std::string(argv[1]) == "--compare") return compare();
  return 24;
}
