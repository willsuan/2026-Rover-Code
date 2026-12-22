#include "lease_v3.hpp"

#include <chrono>
#include <iostream>
#include <string>

using namespace lease_v3;

namespace {
constexpr Contract example{6001, 6, 1, 2, 1000, 5000, -13, 2, 30, 5500};
constexpr Frame drive{Kind::drive, 6001, 6, 1, 2, 1053, 150, -400, 170, 2};

int check() {
  const auto packet = encode(drive);
  if (!packet || !decode(*packet)) return 1;
  for (std::size_t i = 0; i < packet->size() * 8; ++i) {
    auto test = *packet;
    test[i / 8] ^= static_cast<std::uint8_t>(1U << (i % 8));
    if (decode(test)) return 2;
  }
  if (example.deadline(drive, 1042, 1, 1020) != 1188 ||
      example.deadline(drive, 1041, 1, 1020) || example.deadline(drive, 1188, 1, 1020) ||
      example.deadline(drive, 1050, 1, 1038) || example.deadline(drive, 1050, 2, 1020))
    return 3;
  auto peer = example;
  auto boundary = drive;
  peer.offset = max_time;
  boundary.generated = max_time;
  if (peer.deadline(boundary, 1042, 1, 1020)) return 4;
  boundary.mm_s = 1201;
  if (encode(boundary)) return 5;
  return 0;
}

int compare() {
  Bytes bytes{};
  std::int64_t now{}, after{}, last{};
  std::string hex;
  while (std::cin >> hex >> now >> after >> last) {
    if (hex.size() != 2 * bytes.size() || last < 0 || last > 0xffffffffLL) return 6;
    for (std::size_t i = 0; i < bytes.size(); ++i)
      bytes[i] = static_cast<std::uint8_t>(std::stoul(hex.substr(i * 2, 2), nullptr, 16));
    const auto f = decode(bytes);
    if (!f) {
      std::cout << "invalid\n";
      continue;
    }
    if (encode(*f) != bytes) return 7;
    const auto deadline = example.deadline(*f, now, static_cast<std::uint32_t>(last), after);
    std::cout << deadline.value_or(-1) << '\n';
  }
  return 0;
}

int bench() {
  constexpr std::uint32_t count = 1000000;
  std::uint64_t sum = 0;
  Frame f = drive;
  const auto start = std::chrono::steady_clock::now();
  for (std::uint32_t i = 1; i <= count; ++i) {
    f.sequence = i;
    f.generated = 1053 + i % 3800;
    const auto b = encode(f);
    if (!b) return 8;
    const auto got = decode(*b);
    if (!got) return 9;
    const auto until = example.deadline(*got, f.generated, i - 1, 1020);
    if (!until) return 10;
    sum += static_cast<std::uint64_t>(*until) + (*b)[40];
  }
  const std::chrono::duration<double, std::nano> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << "{\"frames\":" << count << ",\"ns_per_frame\":" << elapsed.count() / count
            << ",\"checksum\":" << sum << "}\n";
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) return check();
  const std::string op(argv[1]);
  if (op == "--compare") return compare();
  if (op == "--bench") return bench();
  return 11;
}
