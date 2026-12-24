// Three timed roles, anonymous pipes only. No caller-supplied frames or port.
#include "cadence.hpp"
#include "trial.hpp"

#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <iostream>
#include <limits.h>
#include <string_view>
#include <sys/wait.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {
using namespace cadence;
using timing::monotonic_ns;
using Label = std::string_view;

struct Input {
  Time slot, issued, mask;
  lease_v3::Bytes snapshot;
};

struct Publication {
  Time slot, issued, ready, mask, dropped;
};

struct Delivery {
  Review record;
  bool dropped;
};

struct Arrival {
  Time slot, receipt;
};

void nonblocking(int fd) {
  const int flags = fcntl(fd, F_GETFL);
  if (flags == -1 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) == -1)
    throw std::runtime_error("nonblocking pipe");
}

template <class T>
bool put(int fd, const T& event) {
  static_assert(std::is_trivially_copyable<T>::value && sizeof(T) <= PIPE_BUF);
  for (;;) {
    const auto n = write(fd, &event, sizeof(event));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return false;
    if (n != sizeof(event)) throw std::runtime_error("incomplete handoff");
    return true;
  }
}

template <class T>
bool get(int fd, T& event) {
  for (;;) {
    const auto n = read(fd, &event, sizeof(event));
    if (n < 0 && errno == EINTR) continue;
    if (!n || (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))) return false;
    if (n != sizeof(event)) throw std::runtime_error("incomplete receipt");
    return true;
  }
}

Time until(Time origin, Time release) {
  auto t = monotonic_ns() - origin;
  while (t < release) {
    std::this_thread::sleep_for(std::chrono::nanoseconds(timing::pause_ns(release - t)));
    t = monotonic_ns() - origin;
  }
  return t;
}

void publish(int fd, Time origin, Time count, Label fault,
             std::vector<Publication>& sent) {
  for (Time i = 0; i < count; ++i) {
    const auto now = until(origin, i * spacing);
    i = std::max(i, now / spacing);
    if (i >= count) break;
    const bool pause = i >= 30 && i < 56;
    const bool issue = i % 5 == 0 && !(pause && fault == "source");
    const bool acquire = i % 2 == 0 && !(pause && fault == "sensor");
    if (!issue && !acquire) continue;
    Input x{i, now, (issue ? 1 : 0) + (acquire ? 2 : 0), {}};
    if (issue) {
      const bool veto = i >= 30 && fault == "stop";
      const auto kind = veto ? lease_v3::Kind::stop : lease_v3::Kind::drive;
      const auto frame = lease_v3::encode(
          {kind, 1, 1, 1, static_cast<std::uint32_t>(2 + i / 5), base + now / ms,
           intent_ms, veto ? 0 : synthetic_value(i), 0, 2});
      if (!frame) throw std::runtime_error("synthetic intent");
      x.snapshot = *frame;
      if (i >= 30 && fault == "invalid") x.snapshot[40] ^= 1;
    }
    const auto ready = monotonic_ns() - origin;
    const bool ok = put(fd, x);
    sent.push_back({i, now, ready, x.mask, ok ? 0 : 1});
  }
}

struct Broker {
  explicit Broker(Time duration)
      : grant{1, 1, 1, 2, base - 30, base + duration, 0, 0, base - 30, base + duration} {
    // Prearranged dry-run acknowledgement, before the measurement origin.
    const auto frame = lease_v3::encode({lease_v3::Kind::ack, 1, 1, 1, 1, base - 20,
                                         intent_ms, 0, 0, 2});
    if (!frame) throw std::runtime_error("synthetic handshake");
    const auto ack = lease_v3::decode(*frame);
    if (!ack || grant.deadline(*ack, base - 10, 0, 0) != base + first_by)
      throw std::runtime_error("handshake deadline");
  }

  void take(const Input& x, Time now) {
    if (x.slot <= state.last || x.issued > now)
      throw std::runtime_error("publisher order");
    state.last = x.slot;
    if (x.mask & 2) {
      state.sensor = x.slot;
      state.acquisition = x.issued;
    }
    if (x.mask & 1) {
      const auto f = lease_v3::decode(x.snapshot);
      if (!f || f->kind != lease_v3::Kind::drive ||
          !grant.deadline(*f, base + now / ms, sequence, base - 10) ||
          f->sequence != 2 + x.slot / 5 || f->mm_s != synthetic_value(x.slot) ||
          f->generated != base + x.issued / ms) {
        state.veto = 1;
        return;
      }
      sequence = f->sequence;
      state.source = x.slot;
      state.generation = x.issued;
    }
  }

  lease_v3::Contract grant;
  std::uint32_t sequence = 1;
  Review state{-1, -1, -1, -1, -1, -1, -1, -1, -1, 0};
};

void broker(int in, int out, Time origin, Time count, Label fault,
            std::vector<Delivery>& queue, Family& direct) {
  Broker b(count * 10);
  bool delayed = false;
  for (Time i = 0; i < count; ++i) {
    auto now = until(origin, phase + i * spacing);
    if (!delayed && now >= 300 * ms && fault == "broker") {
      delayed = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(85));
      now = monotonic_ns() - origin;
    }
    i = std::max(i, (now - phase) / spacing);
    if (i >= count || now >= count * spacing) break;
    Input x{};
    while (get(in, x)) b.take(x, monotonic_ns() - origin);
    auto& r = b.state;
    r.slot = i;
    r.begin = now;
    // Bound intent and clearance independently. Age-only coverage in
    // this fixture represents a positive simulated clearance result.
    r.issue = monotonic_ns() - origin;
    if (r.present() && r.issue / ms >= r.deadline(count * 10)) r.veto = 1;
    r.ready = monotonic_ns() - origin;
    const bool ok = put(out, r);
    direct.observe(r, r.ready);
    queue.push_back({r, !ok});
  }
}

void results(Family& family, Label name) {
  unsigned id = 0;
  for (auto& device : family.devices) {
    const auto s = device.finish();
    std::cout << "D," << name << ',' << id++ << ',' << s.accepted << ',' << s.slot
              << ',' << s.expires << ',' << static_cast<unsigned>(s.reason) << '\n';
  }
}

void receiver(int fd, Time origin, Time count, Label fault) {
  std::vector<Arrival> received;
  received.reserve(static_cast<std::size_t>(count));
  bool delayed = false;
  Family family(count * 10);
  Review r{};
  while (get(fd, r)) {
    if (!delayed && r.slot >= 30 && fault == "reader") {
      delayed = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(85));
    }
    const auto at = monotonic_ns() - origin;
    received.push_back({r.slot, at});
    family.observe(r, at);
  }
  for (const auto a : received)
    std::cout << "R," << a.slot << ',' << a.receipt << '\n';
  results(family, "pipe");
  if (!std::cout.flush()) throw std::runtime_error("receipt log");
}

void run(int argc, char** argv) {
  if (argc != 3) throw std::invalid_argument("cadence SECONDS clean|source|sensor|broker|reader|stop|invalid");
  Time seconds{};
  const Label arg(argv[1]), fault(argv[2]);
  const auto end = arg.data() + arg.size();
  const auto parsed = std::from_chars(arg.data(), end, seconds);
  if (parsed.ec != std::errc{} || parsed.ptr != end || seconds < 1 || seconds > 14400 ||
      (fault != "clean" && fault != "source" && fault != "sensor" && fault != "broker" &&
       fault != "reader" && fault != "stop" && fault != "invalid"))
    throw std::invalid_argument("invalid capture settings");
  const Time count = seconds * 100;
  std::vector<Publication> sent;
  std::vector<Delivery> queue;
  sent.reserve(static_cast<std::size_t>(count));
  queue.reserve(static_cast<std::size_t>(count));
  Family direct(count * 10);
  int a[2], b[2];
  if (pipe(a) || pipe(b)) throw std::runtime_error("anonymous pipes");
  nonblocking(a[0]);
  nonblocking(a[1]);
  nonblocking(b[1]);
  std::signal(SIGPIPE, SIG_IGN);
  std::ios::sync_with_stdio(false);
  const Time origin = monotonic_ns() + 500 * ms;
  const auto pid = fork();  // single-threaded at fork
  if (pid == -1) throw std::runtime_error("receiver process");
  if (pid == 0) {
    close(a[0]); close(a[1]); close(b[1]);
    receiver(b[0], origin, count, fault);
    close(b[0]);
    _exit(0);
  }
  close(b[0]);
  std::exception_ptr pub_error, gate_error;
  std::thread producer([&] {
    try {
      publish(a[1], origin, count, fault, sent);
    } catch (...) {
      pub_error = std::current_exception();
    }
  });
  try {
    broker(a[0], b[1], origin, count, fault, queue, direct);
  } catch (...) {
    gate_error = std::current_exception();
  }
  producer.join();
  close(a[0]); close(a[1]); close(b[1]);
  int status{};
  pid_t child;
  do {
    child = waitpid(pid, &status, 0);
  } while (child < 0 && errno == EINTR);
  if (child != pid || !WIFEXITED(status) || WEXITSTATUS(status))
    throw std::runtime_error("receiver failed");
  if (pub_error) std::rethrow_exception(pub_error);
  if (gate_error) std::rethrow_exception(gate_error);
  // Receipt log precedes these records. No formatting in the timed path.
  for (const auto& x : sent)
    std::cout << "P," << x.slot << ',' << x.issued << ',' << x.ready << ',' << x.mask
              << ',' << x.dropped << '\n';
  for (const auto& d : queue) {
    const auto& r = d.record;
    std::cout << "G," << r.slot << ',' << r.begin << ',' << r.issue << ',' << r.ready
              << ',' << r.last << ',' << r.source << ',' << r.generation << ',' << r.sensor
              << ',' << r.acquisition << ',' << r.veto << ',' << (d.dropped ? 1 : 0) << '\n';
  }
  results(direct, "ready");
  std::cout << "E,1," << seconds << ',' << fault << ',' << sent.size() << ',' << queue.size() << '\n';
  if (!std::cout.flush()) throw std::runtime_error("recording");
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
