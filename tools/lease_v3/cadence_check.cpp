#include "cadence.hpp"

#include <iostream>
#include <stdexcept>

namespace {
using namespace cadence;

void check(bool v) {
  if (!v) throw std::runtime_error("cadence check");
}

Review tick(Time i, Time source, Time sensor) {
  const Time now = spacing * i + phase;
  return {i, now, now, now, std::max(source, sensor), source, source * spacing, sensor,
          sensor * spacing, 0};
}

void normal() {
  Family family(1000);
  for (Time i = 0; i < 100; ++i) {
    const auto row = tick(i, i - i % 5, i - i % 2);
    family.observe(row, row.ready + ms);
  }
  const auto one = family.devices[0].finish();
  const auto two = family.devices[1].finish();
  const auto three = family.devices[2].finish();
  check(one.reason == Fault::expired && one.slot == 5 && one.expires == 45);
  check(two.reason == Fault::none && two.accepted == 50);
  check(three.reason == Fault::none && three.accepted == 100);
}

void exclusive() {
  for (const Time delta : {-1, 0, 1}) {
    Monitor device(Mode::every, 1000);
    const auto first = tick(0, 0, 0);
    device.observe(first, first.ready);
    device.observe(tick(1, 0, 0), 45 * ms + delta);
    const auto result = device.finish();
    check(result.accepted == (delta < 0 ? 2 : 1));
    check(result.reason == (delta < 0 ? Fault::terminal : Fault::expired));
  }
}

void independent_deadlines() {
  Monitor sensor(Mode::every, 1000), source(Mode::every, 1000);
  for (Time i = 0; i < 100; ++i) {
    const auto a = tick(i, i - i % 5, 0);
    sensor.observe(a, a.ready);
    const auto b = tick(i, 0, i - i % 2);
    source.observe(b, b.ready);
  }
  const auto missing = sensor.finish(), stale = source.finish();
  check(missing.accepted == 10 && missing.expires == 100 && missing.slot == 10);
  check(stale.accepted == 15 && stale.expires == 150 && stale.slot == 15);
}

void veto() {
  Family test(1000);
  for (Time i = 0; i < 100; ++i) {
    auto r = tick(i, i - i % 5, i - i % 2);
    r.veto = i == 3;
    test.observe(r, r.ready);
  }
  for (auto& device : test.devices) {
    const auto outcome = device.finish();
    check(outcome.reason == Fault::veto && outcome.slot == 3);
  }
}

void no_input() {
  Monitor wait(Mode::every, 1000);
  const auto initial = wait.finish();
  check(initial.accepted == 0 && initial.reason == Fault::terminal && initial.expires == first_by);
  Monitor late(Mode::every, 1000);
  const auto release = tick(13, 10, 12);
  late.observe(release, release.ready);
  const auto no = late.finish();
  check(no.reason == Fault::expired && no.accepted == 0);
}
}  // namespace

int main() {
  try {
    normal();
    exclusive();
    independent_deadlines();
    veto();
    no_input();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
