// Disconnected local handoff measurement. Only a release index crosses the pipe.
#include "trial.hpp"

#include <cerrno>
#include <charconv>
#include <chrono>
#include <exception>
#include <fcntl.h>
#include <iostream>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using timing::Time;
using timing::monotonic_ns;
using timing::ms;

struct Send {
  Time index, issue, ready;
};
struct Receipt {
  Time index, observed;
};

Time number(std::string_view text, Time low, Time high) {
  Time value{};
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value < low || value > high)
    throw std::invalid_argument("invalid integer or range");
  return value;
}

void receive(int fd, Time origin, bool inject, std::vector<Receipt>& receipts) {
  for (;;) {
    Time index;
    const auto size = read(fd, &index, sizeof(index));
    if (size < 0 && errno == EINTR) continue;
    if (!size) return;
    if (size != sizeof(index)) throw std::runtime_error("incomplete release index");
    if (inject && receipts.size() == 5)
      std::this_thread::sleep_for(std::chrono::milliseconds(65));
    const Time now = monotonic_ns();
    receipts.push_back({index, now - origin});
  }
}

void produce(int fd, Time origin, Time count, Time period, bool staged,
             bool drop, std::vector<Send>& sent) {
  for (Time index = 0; index < count; ++index) {
    const Time target = origin + index * period;
    Time now = monotonic_ns();
    while (now < target) {
      const Time left = target - now;
      std::this_thread::sleep_for(std::chrono::nanoseconds(staged ? timing::pause_ns(left) : left));
      now = monotonic_ns();
    }
    index = std::max(index, (now - origin) / period);
    if (index >= count) break;
    if (!timing::trial(index)) throw std::runtime_error("fixture failure");
    const Time ready = monotonic_ns();
    if (!drop || sent.size() != 5) {
      ssize_t n;
      do {
        n = write(fd, &index, sizeof(index));
      } while (n < 0 && errno == EINTR);
      // A full pipe counts as loss. Do not block or retry stale records.
      if (n != sizeof(index) && !(n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)))
        throw std::runtime_error("pipe write");
    }
    sent.push_back({index, now - origin, ready - origin});
  }
}

void run(int argc, char** argv) {
  if (argc != 5 && argc != 6)
    throw std::invalid_argument(
        "usage: pipe_capture SECONDS PERIOD_MS staged|single clean|drop|stall [ORIGIN_NS]");
  const Time seconds = number(argv[1], 1, 7200);
  const Time period = number(argv[2], 10, 20);
  const std::string_view mode(argv[3]), fault(argv[4]);
  if ((period != 10 && period != 20) || (mode != "staged" && mode != "single") ||
      (fault != "clean" && fault != "drop" && fault != "stall"))
    throw std::invalid_argument("unsupported scenario");
  const Time count = seconds * 1000 / period;
  std::vector<Send> sent;
  std::vector<Receipt> receipts;
  sent.reserve(static_cast<std::size_t>(count));
  receipts.reserve(static_cast<std::size_t>(count));
  for (Time i = 0; i < 8; ++i)
    if (!timing::trial(i)) throw std::runtime_error("warmup");
  const Time now = monotonic_ns();
  const Time origin =
      argc == 6 ? number(argv[5], now + 2 * ms, now + 10000 * ms) : now + 150 * ms;
  int fds[2];
  if (pipe(fds) || fcntl(fds[1], F_SETFL, O_NONBLOCK) == -1)
    throw std::runtime_error("local pipe unavailable");

  std::exception_ptr tx_error, rx_error;
  std::thread reader([&] {
    try {
      receive(fds[0], origin, fault == "stall", receipts);
    } catch (...) {
      rx_error = std::current_exception();
    }
  });
  try {
    produce(fds[1], origin, count, period * ms, mode == "staged", fault == "drop", sent);
  } catch (...) {
    tx_error = std::current_exception();
  }
  close(fds[1]);
  reader.join();
  close(fds[0]);
  if (rx_error) std::rethrow_exception(rx_error);
  if (tx_error) std::rethrow_exception(tx_error);
  std::ios::sync_with_stdio(false);
  std::cout << "{\"format\":\"receipt-v1\",\"run\":\"pipe-" << mode << '-' << fault
            << "\",\"epoch\":1,\"period_ms\":" << period
            << ",\"duration_ms\":" << seconds * 1000
            << ",\"first_by_ms\":150,\"clock\":\"common\",\"rate_ppm\":0}\n";
  for (auto s : sent)
    std::cout << "S," << s.index << ',' << s.issue << ',' << s.ready << ','
              << s.issue / ms + 40 << '\n';
  for (auto r : receipts)
    std::cout << "R," << r.index << ',' << r.observed << '\n';
  std::cout << "E," << sent.size() << ',' << receipts.size() << ",0\n";
  if (!std::cout.flush()) throw std::runtime_error("write capture");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
