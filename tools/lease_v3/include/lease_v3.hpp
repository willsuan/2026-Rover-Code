// Pure record codec and interval check for disconnected review. No I/O.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace lease_v3 {

using Bytes = std::array<std::uint8_t, 44>;
using Time = std::int64_t;
constexpr Time max_time = (Time{1} << 62) - 1;

enum class Kind : std::uint8_t { offer = 1, ack, drive, heartbeat, stop, release };

struct Frame {
  Kind kind;
  std::uint64_t session;
  std::uint32_t boot, generation, sequence;
  Time generated;
  std::uint16_t ttl;
  int mm_s, mrad_s;
  std::uint8_t source;

  bool valid() const {
    return kind >= Kind::offer && kind <= Kind::release && session && boot && generation &&
           sequence && generated >= 0 && generated <= max_time && ttl && ttl <= 150 &&
           mm_s >= -1200 && mm_s <= 1200 && mrad_s >= -1800 && mrad_s <= 1800 &&
           source >= 1 && source <= 3 && (kind == Kind::drive || (!mm_s && !mrad_s));
  }
};

namespace detail {
inline constexpr auto table() {
  std::array<std::uint32_t, 256> out{};
  for (std::uint32_t i = 0; i < out.size(); ++i) {
    auto v = i;
    for (int j = 0; j < 8; ++j) v = (v >> 1) ^ ((v & 1U) ? 0xedb88320U : 0U);
    out[i] = v;
  }
  return out;
}

inline std::uint32_t crc(const Bytes& frame) {
  static constexpr auto lut = table();
  std::uint32_t state = 0xffffffffU;
  for (std::size_t i = 0; i < 40; ++i)
    state = (state >> 8) ^ lut[(state ^ frame[i]) & 255U];
  return ~state;
}

inline void put(Bytes& out, std::size_t at, std::size_t size, std::uint64_t value) {
  while (size) {
    out[at + --size] = static_cast<std::uint8_t>(value);
    value >>= 8;
  }
}

inline std::uint64_t get(const Bytes& in, std::size_t at, std::size_t size) {
  std::uint64_t result = 0;
  for (std::size_t i = 0; i < size; ++i) result = (result << 8) | in[at + i];
  return result;
}

inline int signed16(const Bytes& in, std::size_t offset) {
  const int x = static_cast<int>(get(in, offset, 2));
  return x < 32768 ? x : x - 65536;
}
}  // namespace detail

inline std::optional<Bytes> encode(const Frame& f) {
  if (!f.valid()) return std::nullopt;
  Bytes b{'R', 'V', 3, static_cast<std::uint8_t>(f.kind)};
  detail::put(b, 4, 8, f.session);
  detail::put(b, 12, 4, f.boot);
  detail::put(b, 16, 4, f.generation);
  detail::put(b, 20, 4, f.sequence);
  detail::put(b, 24, 8, static_cast<std::uint64_t>(f.generated));
  detail::put(b, 32, 2, f.ttl);
  detail::put(b, 34, 2, static_cast<std::uint16_t>(f.mm_s));
  detail::put(b, 36, 2, static_cast<std::uint16_t>(f.mrad_s));
  b[38] = f.source;
  detail::put(b, 40, 4, detail::crc(b));
  return b;
}

inline std::optional<Frame> decode(const Bytes& b) {
  using detail::get;
  if (b[0] != 'R' || b[1] != 'V' || b[2] != 3 || b[39] != 0 ||
      get(b, 40, 4) != detail::crc(b) || get(b, 24, 8) > static_cast<std::uint64_t>(max_time))
    return std::nullopt;
  Frame f{static_cast<Kind>(b[3]), get(b, 4, 8), static_cast<std::uint32_t>(get(b, 12, 4)),
          static_cast<std::uint32_t>(get(b, 16, 4)), static_cast<std::uint32_t>(get(b, 20, 4)),
          static_cast<Time>(get(b, 24, 8)), static_cast<std::uint16_t>(get(b, 32, 2)),
          detail::signed16(b, 34), detail::signed16(b, 36), b[38]};
  if (!f.valid()) return std::nullopt;
  return f;
}

struct Contract {
  std::uint64_t session;
  std::uint32_t boot, generation;
  std::uint8_t source;
  Time opened, closes, offset, error, mapped_from, mapped_until;

  // The caller handles stop/release before this check, and validates
  // the acknowledgement state separately. A valid interval alone is
  // never a permit to apply motion.
  std::optional<Time> deadline(const Frame& f, Time now, std::uint32_t last, Time after,
                               Time ceiling = 150) const {
    if (!f.valid() || f.session != session || f.boot != boot || f.generation != generation ||
        f.source != source || f.sequence <= last || error < 0 || error > 2 ||
        ceiling < 1 || ceiling > 150 || offset < -max_time || offset > max_time ||
        mapped_from < 0 || mapped_from > opened || opened > now || now >= closes ||
        closes > mapped_until || mapped_until > max_time || after < 0 || after > max_time)
      return std::nullopt;
    const auto center = f.generated + offset;  // Both operands bounded by max_time.
    if (center > now - error || center <= std::max(opened, after) + error) return std::nullopt;
    const auto expires = std::min(closes, center - error + std::min<Time>(ceiling, f.ttl));
    if (expires <= now) return std::nullopt;
    return expires;
  }
};

}  // namespace lease_v3
